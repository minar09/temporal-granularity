"""Research visualization for i2v training dynamics (motion / drift / stagnation).

Called periodically (rank 0 only) from the trainer. From a generated rollout latent
it derives the maps that map directly onto the phenomena we care about, logs them to
Weights & Biases, and writes efficient artifacts to disk for publication:

  - decoded video (mp4)                  : the phenomenon itself
  - motion map   = |x_t - x_{t-1}|       : WHERE motion is; stagnation = it fades
  - drift  map   = |x_t - x_0|           : background drift accumulation
  - motion-energy / drift vs frame curves: stagnation / drift ONSET (the key plots)
  - per-channel latent grid              : raw feature maps
  - attention-to-anchor vs frame         : WHY drift happens (model leaves frame 0)
  - <step>.npz (fp16 latent + maps)      : post-hoc / paper figures

Everything is best-effort and wrapped so a viz failure never takes down training.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    _MPL = True
except Exception:
    _MPL = False

try:
    import imageio.v2 as imageio
except Exception:
    try:
        import imageio
    except Exception:
        imageio = None


def _up(x, scale=4):
    """Nearest-upsample [T,H,W] or [T,3,H,W] for legibility."""
    t = torch.as_tensor(x).float()
    if t.dim() == 3:
        t = t[:, None]
        t = F.interpolate(t, scale_factor=scale, mode="nearest")[:, 0]
    else:
        t = F.interpolate(t, scale_factor=scale, mode="nearest")
    return t.numpy()


def _heat(seq, vmax=None):
    """[T,H,W] float -> [T,3,H,W] uint8 heatmap (inferno)."""
    seq = np.asarray(seq, dtype=np.float32)
    vmax = float(vmax if vmax is not None else seq.max() + 1e-8)
    m = np.clip(seq / vmax, 0, 1)
    if _MPL:
        rgb = cm.get_cmap("inferno")(m)[..., :3]
    else:
        rgb = np.stack([m, m, m], axis=-1)
    return (rgb * 255).astype(np.uint8).transpose(0, 3, 1, 2)


def _to_uint8_video(pixels):
    """[F,C,H,W] in [-1,1] -> [F,C,H,W] uint8 in [0,255]."""
    v = (pixels.float() * 0.5 + 0.5).clamp(0, 1) * 255.0
    return v.round().to(torch.uint8).cpu().numpy()


@torch.no_grad()
def log_visualizations(step, pred_image, initial_latent, vae, attn_records=None,
                       wandb_run=None, out_dir=None, region_mask=None,
                       video_stride=4, max_decode_frames=33):
    """Build + log all visualizations for one generated rollout.

    pred_image:     [B,F,C,H,W] generator latent (sample 0 is used).
    initial_latent: [B,1,C,H,W] conditioning image latent (anchor).
    attn_records:   list of {"frame","anchor_attn","sink_attn"} from causal_model.
    """
    media = {}
    scalars = {}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    x = pred_image[0].float().cpu()                  # [F,C,H,W] latent
    Fr = x.shape[0]
    anchor = initial_latent[0, :1].float().cpu() if initial_latent is not None else x[:1]

    # ---- latent-space motion / drift maps + curves ---------------------------
    motion = (x[1:] - x[:-1]).abs().mean(1)          # [F-1,H,W]
    drift = (x - anchor).abs().mean(1)               # [F,H,W]
    motion_curve = motion.mean(dim=(-1, -2)).numpy()  # [F-1] stagnation curve
    if region_mask is not None:
        m = region_mask.reshape(1, *region_mask.shape[-2:]).float().cpu()
        w_static = (1.0 - m.clamp(0, 1))
        denom = w_static.sum() + 1e-6
        drift_curve = (drift * w_static).sum(dim=(-1, -2)).numpy() / float(denom)
    else:
        drift_curve = drift.mean(dim=(-1, -2)).numpy()

    if wandb_run is not None:
        import wandb
        media["viz/motion_map"] = wandb.Video(_heat(_up(motion)), fps=8, format="mp4")
        media["viz/drift_map"] = wandb.Video(_heat(_up(drift)), fps=8, format="mp4")
    scalars["viz/motion_energy_mean"] = float(motion_curve.mean())
    scalars["viz/motion_energy_last"] = float(motion_curve[-1])
    scalars["viz/drift_last"] = float(drift_curve[-1])

    # ---- decoded video -------------------------------------------------------
    try:
        idx = list(range(0, Fr, max(1, Fr // max_decode_frames + 1))) or [0]
        dec = vae.decode_to_pixel(pred_image[:1, idx])   # handles the latent dtype itself
        vid = _to_uint8_video(dec[0])                # [f,C,H,W]
        if wandb_run is not None:
            import wandb
            media["viz/decoded"] = wandb.Video(vid, fps=8, format="mp4")
        if out_dir and imageio is not None:
            imageio.mimsave(os.path.join(out_dir, f"{step:06d}_decoded.mp4"),
                            list(vid.transpose(0, 2, 3, 1)), fps=8)
    except Exception as e:
        print(f"[viz][warn] decode failed: {repr(e)}")

    # ---- per-channel latent grid (mid frame) ---------------------------------
    try:
        mid = x[Fr // 2]                              # [C,H,W]
        chans = mid.numpy()
        cmin = chans.reshape(chans.shape[0], -1).min(1)[:, None, None]
        cmax = chans.reshape(chans.shape[0], -1).max(1)[:, None, None]
        norm = (chans - cmin) / (cmax - cmin + 1e-6)
        grid = _heat(norm)                           # [C,3,h,w]
        if wandb_run is not None:
            import wandb
            media["viz/latent_channels"] = [wandb.Image(g.transpose(1, 2, 0)) for g in grid]
    except Exception as e:
        print(f"[viz][warn] channel grid failed: {repr(e)}")

    # ---- curves (matplotlib) -------------------------------------------------
    if _MPL:
        try:
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
            ax[0].plot(range(1, Fr), motion_curve, marker=".")
            ax[0].set_title("motion energy vs frame (stagnation)")
            ax[0].set_xlabel("frame"); ax[0].set_ylabel("|x_t - x_{t-1}|")
            ax[1].plot(range(Fr), drift_curve, marker=".", color="crimson")
            ax[1].set_title("static-region drift vs frame")
            ax[1].set_xlabel("frame"); ax[1].set_ylabel("|x_t - x_0|")
            fig.tight_layout()
            if wandb_run is not None:
                import wandb
                media["viz/curves"] = wandb.Image(fig)
            if out_dir:
                fig.savefig(os.path.join(out_dir, f"{step:06d}_curves.png"), dpi=120)
            plt.close(fig)
        except Exception as e:
            print(f"[viz][warn] curves failed: {repr(e)}")

    # ---- attention-to-anchor vs frame ----------------------------------------
    attn_anchor = attn_sink = None
    if attn_records:
        try:
            frames = sorted(set(r["frame"] for r in attn_records))
            attn_anchor = np.array(
                [np.mean([r["anchor_attn"] for r in attn_records if r["frame"] == f])
                 for f in frames])
            attn_sink = np.array(
                [np.mean([r["sink_attn"] for r in attn_records if r["frame"] == f])
                 for f in frames])
            scalars["viz/anchor_attn_mean"] = float(attn_anchor.mean())
            scalars["viz/anchor_attn_last"] = float(attn_anchor[-1])
            if _MPL:
                fig, ax = plt.subplots(figsize=(5, 3.2))
                ax.plot(frames, attn_anchor, marker=".", label="anchor (frame 0)")
                ax.plot(frames, attn_sink, marker=".", label="sink frames")
                ax.set_title("attention to anchor/sink vs frame (drift)")
                ax.set_xlabel("rollout frame"); ax.set_ylabel("attention mass")
                ax.legend(); fig.tight_layout()
                if wandb_run is not None:
                    import wandb
                    media["viz/attn_anchor"] = wandb.Image(fig)
                if out_dir:
                    fig.savefig(os.path.join(out_dir, f"{step:06d}_attn.png"), dpi=120)
                plt.close(fig)
        except Exception as e:
            print(f"[viz][warn] attention plot failed: {repr(e)}")

    # ---- efficient raw dump for post-hoc analysis ----------------------------
    if out_dir:
        try:
            np.savez_compressed(
                os.path.join(out_dir, f"{step:06d}_latents.npz"),
                latent=x.numpy().astype(np.float16),
                anchor=anchor.numpy().astype(np.float16),
                motion_curve=motion_curve.astype(np.float32),
                drift_curve=drift_curve.astype(np.float32),
                attn_anchor=(attn_anchor if attn_anchor is not None else np.array([])),
                attn_sink=(attn_sink if attn_sink is not None else np.array([])))
        except Exception as e:
            print(f"[viz][warn] npz dump failed: {repr(e)}")

    # ---- emit to wandb -------------------------------------------------------
    if wandb_run is not None:
        try:
            import wandb
            wandb.log({**scalars, **media}, step=step)
        except Exception as e:
            print(f"[viz][warn] wandb.log failed: {repr(e)}")
    return scalars
