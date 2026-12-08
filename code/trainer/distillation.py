import gc
import logging
from utils.dataset import cycle
from utils.dataset import TextDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
from model import DMD
import torch
import wandb
import time
import os


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            # Tolerate placeholder/missing wandb_* (the config ships {your key} which
            # OmegaConf parses as a dict, not a string). A real string key is used for
            # explicit login; otherwise fall back to cached `wandb login` / WANDB_API_KEY.
            def _wb(v):
                return v if (isinstance(v, str) and v and "your " not in v.lower()) else None
            wb_key = _wb(getattr(config, "wandb_key", None))
            try:
                if wb_key:
                    wandb.login(host=config.wandb_host, key=wb_key)
                else:
                    print("[wandb] no valid wandb_key in config; using cached "
                          "`wandb login` / WANDB_API_KEY.")
                    wandb.login(host=config.wandb_host)
                wandb.init(
                    config=OmegaConf.to_container(config, resolve=True),
                    name=config.config_name,
                    mode="online",
                    entity=_wb(getattr(config, "wandb_entity", None)),
                    project=_wb(getattr(config, "wandb_project", None)) or "region-forcing",
                    dir=config.wandb_save_dir
                )
            except Exception as e:
                print(f"[wandb][WARN] init failed ({repr(e)}); disabling wandb for this "
                      f"run (disk viz artifacts still written). Run `wandb login` or set "
                      f"wandb_key to enable.")
                self.disable_wandb = True

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        if config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device)
        elif config.distribution_loss == "rewardeddmd":
            from model import ReDMD
            self.model = ReDMD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        # Save pretrained model state_dicts to CPU
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        # Native i2v needs per-sample conditioning image latents, which come from
        # an LMDB that provides `ode_latent` (the trainer reads the clean first
        # frame as the conditioning image). T2V uses prompts only.
        if getattr(config, "i2v", False):
            from utils.dataset import ODERegressionLMDBDataset
            dataset = ODERegressionLMDBDataset(config.data_path)
            try:
                _probe = dataset[0]
                assert "ode_latent" in _probe, "i2v dataset must provide 'ode_latent'"
            except Exception as e:
                raise RuntimeError(
                    f"i2v=True requires an LMDB with 'ode_latent' at data_path='{config.data_path}'. "
                    f"Build one with scripts/build_i2v_lmdb.py. Underlying error: {repr(e)}")
        else:
            dataset = TextDataset(config.data_path)
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        # num_workers default 0: precomputed latents load instantly, and >0 workers
        # need /dev/shm, which is tiny in many containers (causes "No space left on
        # device" / dataloader bus errors). Raise via config.num_workers only if you
        # have a large dataset AND a big --shm-size.
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=getattr(config, "num_workers", 0))

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            print(f"Setting up EMA with weight {ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        if getattr(config, "generator_ckpt", False):
            print(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
                fixed = {}
                for k, v in state_dict.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            elif "generator_ema" in state_dict:
                gen_sd = state_dict["generator_ema"]
                fixed = {}
                for k, v in gen_sd.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            self.model.generator.load_state_dict(
                state_dict, strict=True
            )

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None

    def save(self):
        print("Start gathering distributed model states...")
        # Only gather what we actually save: the EMA branch needs no raw-generator
        # gather, and the fake-critic was being gathered but never saved/used (a
        # multi-GB FSDP all-gather spike every log_iters -> dropped).
        if self.config.ema_start_step < self.step:
            state_dict = {
                "generator_ema": self.generator_ema.full_state_dict(self.model.generator),
            }
        else:
            state_dict = {
                "generator": fsdp_state_dict(self.model.generator),
            }

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))
        # CRITICAL: rank-0's multi-GB disk write can take minutes (slow/overlay FS).
        # Without this barrier the other ranks race into the next FSDP all-gather
        # (PG-1, fixed 600s watchdog) and time out -> the recurring ~step-250 NCCL
        # hang. This barrier runs on the DEFAULT PG (60-min timeout) and absorbs it.
        if dist.is_initialized():
            dist.barrier()

    def save_critic(self):
        print("Start gathering distributed model states...")
        
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        
        state_dict = critic_state_dict

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))
            
    def fwdbwd_one_step(self, batch, train_generator, clean_latent=None):
        self.model.eval()  # prevent any randomness (e.g. dropout)

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if self.config.i2v:
            # clean_latent = None #original code here
            image_latent = batch["ode_latent"][:, -1][:, 0:1, ].to(
                device=self.device, dtype=self.dtype)
        else:
            # clean_latent = None #original code here
            image_latent = None

        # Optional CLIPSeg flow mask for region-aware losses (i2v only; present
        # only if the LMDB was built with --region_mask).
        region_mask = None
        if self.config.i2v and "region_mask" in batch:
            region_mask = batch["region_mask"].to(
                device=self.device, dtype=self.dtype)

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)

            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

        # Step 3: Store gradients for the generator (if training the generator)
        if train_generator:
            gen_kwargs = dict(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                initial_latent=image_latent if self.config.i2v else None,
                region_mask=region_mask,
            )
            # Re-DMD needs the prompts (for the VLM reward) and the reward temperature.
            if self.config.distribution_loss == "rewardeddmd":
                gen_kwargs["text_prompts"] = text_prompts
                gen_kwargs["beta"] = getattr(self.config, "beta", 1.0)
            generator_loss, generator_log_dict = self.model.generator_loss(**gen_kwargs)
           
            generator_loss.backward()
            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm})

            return generator_log_dict
        else:
            generator_log_dict = {}

        # Step 4: Store gradients for the critic (if training the critic)
        critic_loss, critic_log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent if self.config.i2v else None
        )

        critic_loss.backward()
        critic_grad_norm = self.model.fake_score.clip_grad_norm_(
            self.max_grad_norm_critic)

        critic_log_dict.update({"critic_loss": critic_loss,
                                "critic_grad_norm": critic_grad_norm})

        return critic_log_dict


    def _run_visualization(self, batch):
        """Render + log the periodic research visualizations for one rollout."""
        from wan.modules import causal_model as _cm
        try:
            from trainer.visualize import log_visualizations
            pred = getattr(self.model, "_viz_pred_image", None)
            if pred is None:
                return
            anchor = None
            if self.config.i2v:
                anchor = batch["ode_latent"][:, -1][:, 0:1].to(
                    device=self.device, dtype=self.dtype)
            rmask = batch.get("region_mask")
            if rmask is not None:
                rmask = rmask[0]
            records = list(_cm._ATTN_RECORDS) if getattr(self, "_viz_attn", False) else None
            wb = wandb if not self.disable_wandb else None
            log_visualizations(
                self.step, pred, anchor, self.model.vae, records,
                wandb_run=wb, out_dir=os.path.join(self.output_path, "viz"),
                region_mask=rmask)
            print(f"[viz] step {self.step}: logged "
                  f"({'wandb+disk' if wb else 'disk'})"
                  f"{', attn' if records else ''}")
        except Exception as e:
            print(f"[viz][warn] visualization failed: {repr(e)}")
        finally:
            self.model.viz_capture = False
            _cm._ATTN_CAPTURE = False
            self.model._viz_pred_image = None

    def train(self):
        start_step = self.step
       
        while True:
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

            # Train the generator
            if TRAIN_GENERATOR:
                # Research viz every viz_interval: capture this rollout's latents +
                # attention-to-anchor. `viz_now` is computed on ALL ranks; the actual
                # capture/log is rank-0 only (do_viz), but a barrier afterwards (on the
                # default 60-min PG) resyncs everyone so rank-0's viz work can't desync
                # the others into the 600-s FSDP collective timeout. Gated -> no-op off.
                viz_now = (int(getattr(self.config, "viz_interval", 0)) > 0
                           and self.step > 0
                           and self.step % int(self.config.viz_interval) == 0)
                do_viz = viz_now and self.is_main_process
                if do_viz:
                    from wan.modules import causal_model as _cm
                    self.model.viz_capture = True
                    self._viz_attn = bool(getattr(self.config, "viz_attn", True))
                    if self._viz_attn:
                        _cm._ATTN_CAPTURE = True
                        _cm._ATTN_RECORDS.clear()

                self.generator_optimizer.zero_grad(set_to_none=True)

                batch = next(self.dataloader)
                generator_log_dict = self.fwdbwd_one_step(batch, True)

                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)

                if do_viz:
                    self._run_visualization(batch)
                if viz_now and dist.is_initialized():
                    dist.barrier()   # all ranks wait for rank-0 viz (default PG, 60-min)

            # Train the critic
            self.critic_optimizer.zero_grad(set_to_none=True)
            batch = next(self.dataloader)
            critic_log_dict = self.fwdbwd_one_step(batch, False)
                
            self.critic_optimizer.step()

            # Increment the step since we finished gradient update
            self.step += 1

            # Create EMA params (if not already created)
            if (self.step >= self.config.ema_start_step) and \
                    (self.generator_ema is None) and (self.config.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.config.ema_weight)

            # Save the model
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Logging
            if self.is_main_process:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                        }
                    )
                    # Surface the region-aware / faithfulness / reward diagnostics so
                    # they are visible even with --disable-wandb. region_dynamic_var
                    # is what you watch to calibrate region_dynamic_floor.
                    for k in ("faith_loss", "faith_color_loss", "faith_struct_loss",
                              "region_static_loss", "region_dynamic_loss",
                              "region_dynamic_var", "reward_weight"):
                        if k in generator_log_dict:
                            v = generator_log_dict[k]
                            wandb_loss_dict[k] = v.mean().item() if torch.is_tensor(v) else float(v)

                wandb_loss_dict.update(
                    {
                        "critic_loss": critic_log_dict["critic_loss"].mean().item(),
                        "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
                    }
                )

                if not self.disable_wandb:
                    wandb.log(wandb_loss_dict, step=self.step)
                # Console line every generator update (essential when wandb is off).
                if TRAIN_GENERATOR:
                    logging.info("[step %d] %s" % (
                        self.step,
                        " ".join(f"{k}={wandb_loss_dict[k]:.5f}" for k in wandb_loss_dict)))

            if self.step % self.config.gc_interval == 0:
                if dist.get_rank() == 0:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

            max_steps = int(getattr(self.config, "max_steps", 0) or 0)
            if max_steps > 0 and self.step >= max_steps:
                if self.is_main_process:
                    logging.info("Reached max_steps=%d; stopping training.", max_steps)
                break

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time
