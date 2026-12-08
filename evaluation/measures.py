"""Measures used in the paper, for one scene and a set of videos generated from the same photo.

The functions are copies of the scorer that produced the released scores (same constants, same
order of operations). Only file locations were turned into arguments.

Region masks follow SNF-Bench v1.1: optical flow (RAFT) over the first 12% of frames sampled at
8 Hz and resized to a height of 288 px, an Otsu split, 5x5 opening and closing, a 4% border removed
from the still region, and a 5x5 erosion. The late window is the last 12% of the sampled frames.

RAFT: use the RAFT code vendored by VBench (``vbench/third_party/RAFT``) and the ``raft-things.pth``
weights. Pass the folder that contains ``core/`` as ``raft_dir``.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

MAX_H, SAMPLE_FPS, WIN_FRAC, MIN_WIN = 288, 8, 0.12, 3


# ------------------------------------------------------------------ video and flow
def load_raft(raft_dir, weights, device='cuda'):
    sys.path.insert(0, str(raft_dir))
    from core.raft import RAFT  # noqa: E402
    from easydict import EasyDict as edict
    model = RAFT(edict({'model': str(weights), 'small': False, 'mixed_precision': False,
                        'alternate_corr': False}))
    ckpt = torch.load(weights, map_location='cpu')
    model.load_state_dict({k.replace('module.', ''): v for k, v in ckpt.items()})
    return model.to(device).eval()


def _padder(shape):
    try:
        from core.utils_core.utils import InputPadder   # VBench layout
    except ImportError:
        from core.utils.utils import InputPadder        # original RAFT layout
    return InputPadder(shape)


def read_frames(path):
    """Frames sampled at 8 Hz, resized to 288 px height, RGB."""
    vid = cv2.VideoCapture(str(path))
    fps = vid.get(cv2.CAP_PROP_FPS) or 24.0
    interval = max(1, round(fps / SAMPLE_FPS))
    raw = []
    while vid.isOpened():
        ok, f = vid.read()
        if not ok:
            break
        raw.append(f)
    vid.release()
    n_raw = len(raw)
    raw = raw[::interval]
    h, w = raw[0].shape[:2]
    nh, nw = MAX_H, int(round(w * MAX_H / h))
    rgb = [cv2.cvtColor(cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
           for f in raw]
    return rgb, fps, interval, n_raw, (w, h)


@torch.no_grad()
def flow_vec(model, a, b, device):
    ta = torch.from_numpy(a).permute(2, 0, 1).float()[None].to(device)
    tb = torch.from_numpy(b).permute(2, 0, 1).float()[None].to(device)
    padder = _padder(ta.shape)
    a2, b2 = padder.pad(ta, tb)
    _, flow = model(a2, b2, iters=20, test_mode=True)
    return padder.unpad(flow)[0].permute(1, 2, 0).cpu().numpy()


# ------------------------------------------------------------------ regions and drift
def build_masks(early_map):
    """SNF-Bench v1.1 still/moving split of a mean early flow-magnitude map."""
    H, W = early_map.shape
    m = early_map / (early_map.max() + 1e-6)
    u8 = np.clip(m * 255, 0, 255).astype(np.uint8)
    thr, dyn = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dyn = dyn > 0
    if dyn.mean() < 0.03:
        k = np.percentile(early_map, 80)
        dyn = early_map >= max(k, 1e-6)
    kernel = np.ones((5, 5), np.uint8)
    dyn_u8 = cv2.morphologyEx(dyn.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    dyn_u8 = cv2.morphologyEx(dyn_u8, cv2.MORPH_CLOSE, kernel)
    dyn = dyn_u8 > 0
    static = ~dyn
    bh, bw = int(H * 0.04), int(W * 0.04)
    border = np.zeros_like(static)
    border[bh:H - bh, bw:W - bw] = True
    static = static & border
    static = cv2.erode(static.astype(np.uint8), kernel).astype(bool)
    return dyn, static


def orb_drift(ref_gray, grays, static, late_idx):
    """Eq. 2: mean over late frames of the median ORB displacement from ``ref_gray`` (percent of
    the frame diagonal), on the still region. Returns (drift, share of late frames with matches)."""
    H, W = ref_gray.shape
    diag = np.sqrt(H ** 2 + W ** 2)
    orb = cv2.ORB_create(nfeatures=1500)
    static_u8 = static.astype(np.uint8) * 255
    kp0, des0 = orb.detectAndCompute(ref_gray, static_u8)
    if des0 is None or len(kp0) < 12:
        return None, 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    disps = []
    for i in late_idx:
        kp1, des1 = orb.detectAndCompute(grays[i], static_u8)
        if des1 is None or len(kp1) < 12:
            continue
        matches = bf.match(des0, des1)
        if len(matches) < 12:
            continue
        pts0 = np.float32([kp0[m.queryIdx].pt for m in matches])
        pts1 = np.float32([kp1[m.trainIdx].pt for m in matches])
        Hm, inl = cv2.findHomography(pts0, pts1, cv2.RANSAC, 3.0)
        if inl is None or inl.sum() < 8:
            d = np.linalg.norm(pts1 - pts0, axis=1)
        else:
            inl = inl.ravel().astype(bool)
            d = np.linalg.norm(pts1[inl] - pts0[inl], axis=1)
        disps.append(np.median(d))
    cov = len(disps) / max(1, len(late_idx))
    if not disps:
        return None, cov
    return float(np.mean(disps) / diag * 100.0), cov


def masked_psnr(a, b, mask):
    if mask.sum() == 0:
        return None
    d = a.astype(np.float32)[mask] - b.astype(np.float32)[mask]
    mse = float((d ** 2).mean())
    return 99.0 if mse <= 1e-10 else float(10 * np.log10(255.0 ** 2 / mse))


def load_photo(path, shape):
    """The conditioning photo as the model saw it (832x480), then at the scorer resolution."""
    nh, nw = shape
    cond = np.array(Image.open(path).convert('RGB').resize((832, 480), Image.BILINEAR))
    return cv2.resize(cond, (nw, nh), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ one scene, many videos
def masked_l1(a, b, mask):
    if mask.sum() == 0:
        return None
    return float(np.abs(a.astype(np.float32)[mask] - b.astype(np.float32)[mask]).mean() / 255.0)


def score_scene(model, device, videos, photo_path):
    """videos: {label: path} for every configuration of ONE scene. They are scored together because
    the shared still region S is the intersection, and the shared moving region D the union, of the
    videos' own regions. Returns (record, masks); the record has the format of
    data/scores/common_support/<dur>/<NN>.json and masks that of <NN>_masks.npz (bit-packed).

    Fields used in the paper: own_mask_fBD_recomputed (drift, Eq. 2, own regions),
    shared_fBD_source_ref (displacement from the photo, shared still region),
    fg_flow_comp_late_px_per_pair (foreground motion), psnr_late_vs_source (fidelity)."""
    vids = {}
    for label, path in videos.items():
        rgb, fps, interval, n_raw, wh = read_frames(path)
        F = len(rgb)
        win = max(MIN_WIN, int(F * WIN_FRAC))
        early = np.mean([np.linalg.norm(flow_vec(model, rgb[i], rgb[i + 1], device), axis=2)
                         for i in range(min(win, F - 1))], 0)
        dyn, static = build_masks(early)
        vids[label] = dict(rgb=rgb, F=F, win=win, dyn=dyn, static=static, fps=fps,
                           interval=interval, n_raw=n_raw, wh=wh)
    S = np.logical_and.reduce([v['static'] for v in vids.values()])
    D = np.logical_or.reduce([v['dyn'] for v in vids.values()])
    nh, nw = S.shape
    cond = load_photo(photo_path, S.shape)
    cond_gray = cv2.cvtColor(cond, cv2.COLOR_RGB2GRAY)

    res = {'shared_static_frac': float(S.mean()), 'shared_dynamic_frac': float(D.mean()), 'configs': {}}
    for label, v in vids.items():
        rgb, F, win = v['rgb'], v['F'], v['win']
        grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]
        late_idx = list(range(F - win, F))
        own_fbd, _ = orb_drift(grays[0], grays, v['static'], late_idx)
        sh_first, cov_first = orb_drift(grays[0], grays, S, late_idx)
        sh_src, cov_src = orb_drift(cond_gray, grays, S, late_idx)
        bg, fg_raw, fg_res = [], [], []
        for i in range(F - win - 1, F - 1):
            f = flow_vec(model, rgb[i], rgb[i + 1], device)
            mag = np.linalg.norm(f, axis=2)
            if S.sum():
                bg.append(mag[S].mean())
                dvx, dvy = np.median(f[..., 0][S]), np.median(f[..., 1][S])
            else:
                dvx = dvy = 0.0
            if D.sum():
                fg_raw.append(mag[D].mean())
                fg_res.append(np.sqrt((f[..., 0] - dvx) ** 2 + (f[..., 1] - dvy) ** 2)[D].mean())
        step = max(1, round(SAMPLE_FPS / 2))  # 2 Hz curve
        curve_t = [i / (v['fps'] / v['interval']) for i in range(0, F, step)]
        curve_psnr = [masked_psnr(rgb[i], cond, S) for i in range(0, F, step)]
        curve_l1 = [masked_l1(rgb[i], cond, S) for i in range(0, F, step)]
        res['configs'][label] = {
            'n_frames_raw': v['n_raw'], 'n_sampled': F, 'win': win,
            'own_static_frac': float(v['static'].mean()),
            'own_mask_fBD_recomputed': own_fbd,
            'shared_fBD_first_frame_ref': sh_first, 'shared_fBD_first_frame_cov': cov_first,
            'shared_fBD_source_ref': sh_src, 'shared_fBD_source_cov': cov_src,
            'psnr_frame0_vs_source': masked_psnr(rgb[0], cond, S),
            'psnr_late_vs_source': float(np.mean([masked_psnr(rgb[i], cond, S) for i in late_idx])) if S.sum() else None,
            'l1_late_vs_source': float(np.mean([masked_l1(rgb[i], cond, S) for i in late_idx])) if S.sum() else None,
            'psnr_late_vs_frame0': float(np.mean([masked_psnr(rgb[i], rgb[0], S) for i in late_idx])) if S.sum() else None,
            'bg_flow_late_px_per_pair': float(np.mean(bg)) if bg else None,
            'fg_flow_raw_late_px_per_pair': float(np.mean(fg_raw)) if fg_raw else None,
            'fg_flow_comp_late_px_per_pair': float(np.mean(fg_res)) if fg_res else None,
            'width_px': nw, 'curve_t_s': curve_t, 'curve_psnr_vs_source': curve_psnr,
            'curve_l1_vs_source': curve_l1,
        }
    masks = dict(shared_static=np.packbits(S), shared_dynamic=np.packbits(D), shape=np.array(S.shape),
                 **{f'static_{k}': np.packbits(v['static']) for k, v in vids.items()})
    return res, masks


def unpack_mask(npz, key):
    shape = tuple(npz['shape'])
    return np.unpackbits(npz[key])[:shape[0] * shape[1]].reshape(shape).astype(bool)


# ------------------------------------------------------------------ appearance on the shared still region
def read_late(path):
    """Only the late window (last 12% of the 8 Hz frames), at the scorer resolution."""
    vid = cv2.VideoCapture(str(path))
    fps = vid.get(cv2.CAP_PROP_FPS) or 24.0
    interval = max(1, round(fps / SAMPLE_FPS))
    raw = []
    while vid.isOpened():
        ok, f = vid.read()
        if not ok:
            break
        raw.append(f)
    vid.release()
    raw = raw[::interval]
    F = len(raw)
    win = max(MIN_WIN, int(F * WIN_FRAC))
    idx = list(range(F - win, F))
    h, w = raw[0].shape[:2]
    nh, nw = MAX_H, int(round(w * MAX_H / h))
    frames = [cv2.cvtColor(cv2.resize(raw[i], (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for i in idx]
    return frames, [i / (fps / interval) for i in idx], F


def orb_one(ref_gray, gray, static_u8, kp0, des0, diag, orb, bf):
    """Displacement of one frame from the photo (percent of the diagonal); None if unmatched."""
    kp1, des1 = orb.detectAndCompute(gray, static_u8)
    if des0 is None or des1 is None or len(kp1) < 12:
        return None
    matches = bf.match(des0, des1)
    if len(matches) < 12:
        return None
    p0 = np.float32([kp0[m.queryIdx].pt for m in matches])
    p1 = np.float32([kp1[m.trainIdx].pt for m in matches])
    Hm, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if inl is None or inl.sum() < 8:
        d = np.linalg.norm(p1 - p0, axis=1)
    else:
        inl = inl.ravel().astype(bool)
        d = np.linalg.norm(p1[inl] - p0[inl], axis=1)
    return float(np.median(d) / diag * 100.0)


def psnr_of(a, b):
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse <= 1e-10 else float(10 * np.log10(255.0 ** 2 / mse))


def appearance(video_path, photo_path, S, lpips_model):
    """Per late frame, on the shared still region S: displacement from the photo (orb), raw PSNR,
    PSNR after removing the mean color (psnr_off), PSNR after a per-channel least-squares gain and
    offset (psnr_aff, Eq. 4), mean Lab differences and CIE76 error (dE), edge strength relative to
    the photo (grad), and LPIPS (AlexNet, spatial, averaged over S). ``lpips_model`` is
    ``lpips.LPIPS(net='alex', spatial=True)`` from lpips==0.1.4. Record format of
    data/scores/common_frames/<dur>/<NN>_<config>.json."""
    frames, times, F = read_late(video_path)
    nh, nw = frames[0].shape[:2]
    assert (nh, nw) == S.shape, ((nh, nw), S.shape)
    cond = load_photo(photo_path, S.shape)
    cg = cv2.cvtColor(cond, cv2.COLOR_RGB2GRAY)
    s_u8 = S.astype(np.uint8) * 255
    orb = cv2.ORB_create(nfeatures=1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    kp0, des0 = orb.detectAndCompute(cg, s_u8)
    if des0 is not None and len(kp0) < 12:
        des0 = None
    diag = np.sqrt(nh ** 2 + nw ** 2)
    c32 = cond.astype(np.float32)
    clab = cv2.cvtColor(c32 / 255.0, cv2.COLOR_RGB2Lab)
    gx, gy = cv2.Sobel(cg.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(cg.astype(np.float32), cv2.CV_32F, 0, 1)
    cgrad = float(np.sqrt(gx ** 2 + gy ** 2)[S].mean()) if S.any() else None
    ct = torch.from_numpy(c32 / 127.5 - 1).permute(2, 0, 1)[None]
    rec = {k: [] for k in ('orb', 'psnr', 'psnr_off', 'psnr_aff', 'dL', 'da', 'db', 'dE', 'grad', 'lpips')}
    for fr in frames:
        f32 = fr.astype(np.float32)
        a, b = f32[S], c32[S]
        rec['orb'].append(orb_one(cg, cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), s_u8, kp0, des0, diag, orb, bf))
        rec['psnr'].append(psnr_of(a, b))
        rec['psnr_off'].append(psnr_of(a - a.mean(0) + b.mean(0), b))
        fit = np.empty_like(a)
        for ch in range(3):
            A = np.c_[a[:, ch], np.ones(len(a))]
            coef = np.linalg.lstsq(A, b[:, ch], rcond=None)[0]
            fit[:, ch] = A @ coef
        rec['psnr_aff'].append(psnr_of(fit, b))
        flab = cv2.cvtColor(f32 / 255.0, cv2.COLOR_RGB2Lab)
        d = flab[S] - clab[S]
        rec['dL'].append(float(d[:, 0].mean()))
        rec['da'].append(float(d[:, 1].mean()))
        rec['db'].append(float(d[:, 2].mean()))
        rec['dE'].append(float(np.sqrt((d ** 2).sum(1)).mean()))
        g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY).astype(np.float32)
        fx, fy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        rec['grad'].append(float(np.sqrt(fx ** 2 + fy ** 2)[S].mean() / cgrad) if cgrad else None)
        with torch.no_grad():
            ft = torch.from_numpy(f32 / 127.5 - 1).permute(2, 0, 1)[None]
            lp = lpips_model(ft, ct)[0, 0].numpy()
        rec['lpips'].append(float(lp[S].mean()))
    return {'n_sampled': F, 'times_s': times, 'shared_static_frac': float(S.mean()), 'frames': rec}
