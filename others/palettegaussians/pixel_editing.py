####palette_only:  44.24s (538 iters, 82.2ms/iter, pixel 0.000469, ΔE 2.30, L21_p 1.5419)
####full:  10.72s (83 iters, 129.2ms/iter, pixel 0.000298, ΔE 2.29, L21_p 0.5163, SH changed >0.01: 113/2699235)

"""
Fine-tune a trained PaletteGaussian model so that the rendered color at a
specified (view, pixel) matches a target RGB color.

Three modes:
  1. palette_only:
       Optimize palette_raw (with black/white frozen). MLP weights are
       re-queried every iteration.
  2. palette_only_baked:
       Same trainable parameters as palette_only, but the per-Gaussian
       palette weights are queried from the MLP ONCE before the loop and
       reused. Numerically equivalent to palette_only, much faster.
  3. full:
       Optimize palette_raw (with black/white frozen) + SH coefficients +
       the hash-MLP weight field. Per-Gaussian geometry stays frozen.

Black and white palette entries are FROZEN (gradient zeroed) in every mode.

Sparsity:
  Palette L2,1 (all modes): encourages whole palette ENTRIES to remain unchanged
  SH L2,1 (full mode only): encourages few GAUSSIANS to have non-zero SH delta

Stopping criteria (whichever fires first):
  - target-pixel L2 loss < --tolerance (default 1e-4)
  - target-pixel CIELAB ΔE76 < --jnd_threshold (default 2.3, the standard JND)

Outputs (per mode), files all in --out directory:
  - <scene>-pg-finetuned-<mode>.npz                  (Gaussian state + weights)
  - <scene>-pg-finetuned-<mode>_mlp.pt               (MLP state)
  - <scene>-pg-finetuned-<mode>_log.json             (timing / loss curves)
  - <scene>-pg-finetuned-<mode>_palette_init.png     (initial palette swatch)
  - <scene>-pg-finetuned-<mode>_palette_optimized.png(optimized palette swatch)
  - <scene>-pg-finetuned-<mode>_pixel_target.png     (target color swatch)
  - <scene>-pg-finetuned-<mode>_pixel_after.png      (after-fine-tune pixel swatch)
  - <scene>-pg-finetuned-<mode>_views/                (folder)
        view_<idx>_<name>.png                        (rendered view from
                                                      finetuned model, no
                                                      marker — the actual
                                                      edit applied across
                                                      camera positions)

If --save_preview is set:
  - <scene>-before.png                                (rendered view, with click marker)
  - <scene>-after-<mode>.png                          (rendered view, with click marker)
  - <scene>-pixel_before.png                          (pixel color before any edit)
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.optim as optim
from PIL import Image, ImageDraw

from gsplat.gsmodel_pg import (
    HashWeightField,
    GSFunction,
    compute_scene_aabb,
)
from gsplat.simplepalettes import palette2swatch, save_image_to_file


VALID_MODES = ('palette_only', 'palette_only_baked', 'full')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gs",   required=True, help=".npz checkpoint from train-pg.py")
    p.add_argument("--mlp",  default=None,
                   help="hash MLP .pt (defaults to <gs>_mlp.pt)")
    p.add_argument("--cam",  required=True, help="camera JSON file")
    p.add_argument("--num_palette", type=int, default=5)

    p.add_argument("--view", type=int, required=True,
                   help="camera index used for the click")
    p.add_argument("--pixel", type=str, required=True,
                   help="'x,y' pixel coordinates")
    p.add_argument("--target_rgb", type=str, required=True,
                   help="'R,G,B' target color, 0-255")
    p.add_argument("--patch_radius", type=int, default=0)

    p.add_argument("--resize", type=float, default=1.0)
    p.add_argument("--focal_scale", type=float, default=None)

    p.add_argument("--modes", type=str,
                   default="palette_only,palette_only_baked,full",
                   help=f"comma-separated subset of: {VALID_MODES}")
    p.add_argument("--max_iters", type=int, default=600)
    p.add_argument("--tolerance", type=float, default=1e-4,
                   help="stop when target-pixel L2 loss < this")
    p.add_argument("--jnd_threshold", type=float, default=2.3,
                   help="stop when target-pixel CIELAB ΔE76 < this. "
                        "ΔE 1.0 = strictly imperceptible, 2.3 = JND, "
                        "5.0 = perceptible-but-acceptable. 0 disables.")
    p.add_argument("--lr_palette", type=float, default=5e-3)
    p.add_argument("--lr_sh",      type=float, default=5e-4)
    p.add_argument("--lr_mlp",     type=float, default=1e-3)
    p.add_argument("--lambda_sparsity", type=float, default=0.01,
                   help="weight for L2,1 palette sparsity")
    p.add_argument("--lambda_sh_sparsity", type=float, default=0.0,
                   help="weight for L2,1 SH sparsity (full mode only)")
    p.add_argument("--seed", type=int, default=104)

    # Visualization options
    p.add_argument("--out", default="finetuned",
                   help="output directory")
    p.add_argument("--save_preview", action='store_true',
                   help="save before/after PNGs of the click view (with marker)")
    p.add_argument("--view_range", type=str, default=None,
                   help="view range to render with the finetuned model, "
                        "format 'start,end' inclusive (e.g. '0,10'). "
                        "If unset, only the click view is rendered. "
                        "Saved without click markers in <scene>-pg-finetuned-"
                        "<mode>_views/.")
    p.add_argument("--marker_radius", type=int, default=10,
                   help="radius of the click-marker circle in pixels")
    p.add_argument("--marker_color", type=str, default="255,255,0",
                   help="'R,G,B' outline color of the click marker (default yellow)")
    p.add_argument("--swatch_size", type=int, default=128,
                   help="side length of the pixel-color swatch PNG")
    p.add_argument("--debug_grads", action='store_true')
    return p.parse_args()


def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

class Camera:
    def __init__(self, c, resize, focal_scale, device='cuda'):
        self.width  = int(c['width']  * resize)
        self.height = int(c['height'] * resize)
        self.fx = c['fx'] * focal_scale
        self.fy = c['fy'] * focal_scale
        self.cx = self.width  / 2.0
        self.cy = self.height / 2.0
        self.tcw = torch.tensor(c['tcw'], dtype=torch.float32, device=device)
        self.Rcw = torch.tensor(c['rotation'], dtype=torch.float32, device=device).T
        self.twc = torch.linalg.inv(self.Rcw) @ (-self.tcw)
        self.name = c.get('img_name', f"view_{c.get('id', '?')}")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_checkpoint(npz_path, mlp_path, num_palette, device='cuda'):
    print(f"Loading {npz_path}")
    gs = np.load(npz_path)

    def get(*names):
        for n in names:
            if n in gs.files:
                return torch.from_numpy(gs[n]).float().to(device)
        raise KeyError(f"None of {names} in {npz_path}; have {gs.files}")

    pws     = get('pws', 'pw')
    rots    = get('rots', 'rot')
    scales  = get('scales', 'scale')
    alphas  = get('alphas', 'alpha')
    shs     = get('shs', 'sh')
    palette = get('palette')

    if alphas.dim() == 1:
        alphas = alphas.unsqueeze(1)

    print(f"  Gaussians: {pws.shape[0]:,}")
    print(f"  SH coeffs: {shs.shape[1]}")
    print(f"  Palette:   {palette.shape[0]} colors")

    print(f"Loading hash MLP from {mlp_path}")
    mlp_state = torch.load(mlp_path, map_location=device)

    if 'aabb_min' in mlp_state and 'aabb_max' in mlp_state:
        aabb = torch.stack([mlp_state['aabb_min'], mlp_state['aabb_max']], dim=0).to(device)
    else:
        aabb = compute_scene_aabb(pws)

    field = HashWeightField(num_palette=num_palette, scene_aabb=aabb).to(device)
    field.load_state_dict(mlp_state)

    return {
        'pws': pws, 'rots': rots, 'scales': scales, 'alphas': alphas,
        'shs': shs, 'palette': palette,
        'field': field,
    }


# ---------------------------------------------------------------------------
# Render via GSFunction (autograd path)
# ---------------------------------------------------------------------------

def render_view_autograd(pws, shs, alphas, scales, rots, palette, weights, cam):
    us = torch.zeros([pws.shape[0], 2], dtype=torch.float32,
                     device='cuda', requires_grad=True)
    image, image_diff, mask = GSFunction.apply(
        pws, shs, palette, weights, alphas, scales, rots, us, cam)
    if image.dim() == 3 and image.shape[0] == 3:
        image = image.permute(1, 2, 0)
    return image


# ---------------------------------------------------------------------------
# Black/white palette identification
# ---------------------------------------------------------------------------

def identify_black_white(palette):
    p = palette.detach()
    black_target = torch.zeros(3, device=p.device)
    white_target = torch.ones(3, device=p.device)
    d_black = ((p - black_target) ** 2).sum(dim=1)
    d_white = ((p - white_target) ** 2).sum(dim=1)
    black_idx = int(d_black.argmin().item())
    white_idx = int(d_white.argmin().item())
    print(f"  Identified black entry: idx {black_idx}  RGB=("
          f"{int(p[black_idx,0]*255)}, {int(p[black_idx,1]*255)}, {int(p[black_idx,2]*255)})")
    print(f"  Identified white entry: idx {white_idx}  RGB=("
          f"{int(p[white_idx,0]*255)}, {int(p[white_idx,1]*255)}, {int(p[white_idx,2]*255)})")
    return black_idx, white_idx


# ---------------------------------------------------------------------------
# Bake weights from a frozen MLP
# ---------------------------------------------------------------------------

def bake_weights(field, pws, chunk=200_000):
    field.eval()
    with torch.no_grad():
        ws = []
        for i in range(0, pws.shape[0], chunk):
            ws.append(field(pws[i:i+chunk]))
        return torch.cat(ws, dim=0).detach()


# ---------------------------------------------------------------------------
# L2,1 group sparsity
# ---------------------------------------------------------------------------

def palette_l21_sparsity(palette, palette_init, eps=1e-8):
    delta = palette - palette_init
    row_norms = torch.sqrt((delta ** 2).sum(dim=1) + eps)
    return row_norms.sum()


def sh_l21_sparsity(shs, shs_init, eps=1e-8):
    delta = shs - shs_init
    row_norms = torch.sqrt((delta ** 2).sum(dim=1) + eps)
    return row_norms.sum()


# ---------------------------------------------------------------------------
# CIELAB ΔE76
# ---------------------------------------------------------------------------

def delta_e_76(rgb_pred, rgb_target):
    """ΔE76: Euclidean distance in CIELAB between two RGB colors in [0, 1]."""
    from skimage.color import rgb2lab
    pred_np   = rgb_pred.detach().cpu().numpy().reshape(1, 1, 3)
    target_np = rgb_target.detach().cpu().numpy().reshape(1, 1, 3)
    lab_pred   = rgb2lab(pred_np).reshape(3)
    lab_target = rgb2lab(target_np).reshape(3)
    return float(np.sqrt(((lab_pred - lab_target) ** 2).sum()))


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def parse_rgb_str(s):
    return tuple(int(x) for x in s.split(","))


def parse_view_range(s):
    """Parse 'start,end' inclusive, returns list of ints."""
    if s is None:
        return None
    try:
        lo, hi = (int(x) for x in s.split(","))
    except Exception:
        raise ValueError(f"--view_range must be 'start,end', got {s!r}")
    if lo > hi:
        raise ValueError(f"--view_range start ({lo}) > end ({hi})")
    return list(range(lo, hi + 1))


def save_palette_swatch(palette_tensor, out_path):
    """Save a single palette as a horizontal swatch PNG."""
    palette_np = palette_tensor.detach().cpu().numpy()
    swatch = np.clip(0, 255, palette2swatch(palette_np) * 255.0).astype(np.uint8)
    save_image_to_file(swatch, out_path, clobber=True)
    return out_path


def save_pixel_swatch(rgb_norm, out_path, side=128):
    """
    Save a single solid-color square PNG.
    rgb_norm: tensor or array of shape (3,) in [0, 1].
    """
    if isinstance(rgb_norm, torch.Tensor):
        rgb_norm = rgb_norm.detach().cpu().numpy()
    rgb_norm = np.asarray(rgb_norm, dtype=np.float32).reshape(3)
    rgb_norm = np.clip(rgb_norm, 0.0, 1.0)
    rgb_u8 = (rgb_norm * 255.0).round().astype(np.uint8)
    img = np.tile(rgb_u8.reshape(1, 1, 3), (side, side, 1))
    Image.fromarray(img).save(out_path)
    return out_path


def save_view_with_marker(image_uint8, pixel_xy, out_path,
                          marker_radius=10, marker_color=(255, 255, 0),
                          marker_width=2):
    """
    Save a rendered view with a circle marking the click location.

    image_uint8: (H, W, 3) uint8 array
    pixel_xy:    (x, y) integer tuple (PIL convention: x = column, y = row)
    """
    img = Image.fromarray(image_uint8).convert('RGB')
    draw = ImageDraw.Draw(img)
    x, y = pixel_xy
    r = marker_radius
    bbox = [x - r, y - r, x + r, y + r]
    draw.ellipse(bbox, outline=marker_color, width=marker_width)
    draw.point([x, y], fill=marker_color)
    img.save(out_path)
    return out_path


def save_plain_view(image_uint8, out_path):
    """Save a rendered view (uint8) as a PNG without any markers."""
    Image.fromarray(image_uint8).convert('RGB').save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Render finetuned model across multiple views
# ---------------------------------------------------------------------------

def render_finetuned_views(ckpt, cameras_json, view_indices,
                            resize, focal_scale, out_folder,
                            device='cuda'):
    """
    Render the finetuned (post-optimization) model from each camera in
    view_indices, save to out_folder/view_<idx>_<name>.png. Plain views,
    no marker.

    Returns: list of saved paths (in same order as view_indices).
    """
    os.makedirs(out_folder, exist_ok=True)
    pws    = ckpt['pws']
    rots   = ckpt['rots']
    scales = ckpt['scales']
    alphas = ckpt['alphas']
    shs    = ckpt['shs']
    palette = ckpt['palette']
    field  = ckpt['field']

    field.eval()
    saved = []

    # Bake weights once: MLP is frozen at this point.
    with torch.no_grad():
        chunk = 200_000
        ws = []
        for i in range(0, pws.shape[0], chunk):
            ws.append(field(pws[i:i+chunk]))
        weights = torch.cat(ws, dim=0).detach()

    for idx in view_indices:
        if idx < 0 or idx >= len(cameras_json):
            print(f"    WARNING: view index {idx} out of range "
                  f"[0, {len(cameras_json)-1}], skipping")
            continue
        cam = Camera(cameras_json[idx], resize, focal_scale, device)
        with torch.no_grad():
            img = render_view_autograd(
                pws, shs, alphas, scales, rots,
                palette, weights, cam)
        img_u8 = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        out_path = os.path.join(out_folder, f"{cam.name}.png")
        save_plain_view(img_u8, out_path)
        saved.append(out_path)

    return saved


# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------

def finetune(ckpt, cam, target_pixel, target_rgb, mode,
             max_iters, tolerance, jnd_threshold,
             lr_palette, lr_sh, lr_mlp,
             lambda_sparsity, lambda_sh_sparsity,
             patch_radius=0, debug_grads=False):
    pws    = ckpt['pws']
    rots   = ckpt['rots']
    scales = ckpt['scales']
    alphas = ckpt['alphas']
    shs    = ckpt['shs']
    palette = ckpt['palette']
    field  = ckpt['field']

    is_palette_mode = mode in ('palette_only', 'palette_only_baked')
    is_full         = mode == 'full'

    px, py = target_pixel
    target_color = torch.tensor(target_rgb, device=pws.device).float() / 255.0

    print(f"\n=== Fine-tuning mode: {mode} ===")
    print(f"  target pixel:        ({px}, {py})")
    print(f"  target color:        RGB({int(target_rgb[0])}, "
          f"{int(target_rgb[1])}, {int(target_rgb[2])})")
    print(f"  patch radius:        {patch_radius}")
    print(f"  lambda_sparsity:     {lambda_sparsity}  (palette L2,1)")
    if is_full:
        print(f"  lambda_sh_sparsity:  {lambda_sh_sparsity}  (SH per-Gaussian L2,1)")
    if jnd_threshold > 0:
        print(f"  stopping criteria:   pixel L2 < {tolerance} or ΔE < {jnd_threshold}")
    else:
        print(f"  stopping criteria:   pixel L2 < {tolerance}")

    palette_init  = palette.clone().detach()
    palette_param = palette.clone().detach().requires_grad_(True)

    shs_init  = shs.clone().detach()
    shs_param = shs.clone().detach()
    if is_full:
        shs_param.requires_grad_(True)

    black_idx, white_idx = identify_black_white(palette_param)
    print(f"  black/white frozen:  yes (idx {black_idx} and {white_idx})")

    if is_full:
        for p in field.parameters():
            p.requires_grad_(True)
        field.train()
    else:
        for p in field.parameters():
            p.requires_grad_(False)
        field.eval()

    pws.requires_grad_(False)
    rots.requires_grad_(False)
    scales.requires_grad_(False)
    alphas.requires_grad_(False)

    weights_baked = None
    if mode == 'palette_only_baked':
        print(f"  Baking weights for {pws.shape[0]:,} Gaussians "
              f"(MLP frozen, queried once)...")
        t_bake = time.time()
        weights_baked = bake_weights(field, pws)
        print(f"  Bake time: {time.time() - t_bake:.2f}s  "
              f"shape={tuple(weights_baked.shape)}")

    adam_groups = [{"params": [palette_param], "lr": lr_palette, "name": "palette"}]
    if is_full:
        adam_groups.append({"params": [shs_param], "lr": lr_sh, "name": "shs"})
        adam_groups.append({"params": list(field.parameters()),
                            "lr": lr_mlp, "name": "mlp"})

    optimizer = optim.Adam(adam_groups, lr=0.0, eps=1e-15)

    history = {
        'pixel_loss': [], 'sparsity_loss': [], 'sh_sparsity_loss': [],
        'total_loss': [], 'delta_e': [],
    }
    t0 = time.time()
    final_iter = 0
    converged_reason = None

    for it in range(max_iters):
        if is_full:
            weights = field(pws)
        elif mode == 'palette_only_baked':
            weights = weights_baked
        else:                                          # palette_only
            with torch.no_grad():
                weights = field(pws).detach()

        image = render_view_autograd(
            pws, shs_param, alphas, scales, rots,
            palette_param, weights, cam,
        )

        H, W, _ = image.shape
        if patch_radius == 0:
            pred = image[py, px]
            pixel_loss = ((pred - target_color) ** 2).sum()
        else:
            r = patch_radius
            y0 = max(0, py - r); y1 = min(H, py + r + 1)
            x0 = max(0, px - r); x1 = min(W, px + r + 1)
            patch = image[y0:y1, x0:x1]
            pixel_loss = ((patch - target_color) ** 2).mean()

        sparsity_loss = palette_l21_sparsity(palette_param, palette_init)

        if is_full and lambda_sh_sparsity > 0:
            sh_sparsity_loss = sh_l21_sparsity(shs_param, shs_init)
        else:
            sh_sparsity_loss = torch.tensor(0.0, device=pws.device)

        loss = (pixel_loss
                + lambda_sparsity * sparsity_loss
                + lambda_sh_sparsity * sh_sparsity_loss)

        loss.backward()

        with torch.no_grad():
            pixel_pred = image[py, px]
            de = delta_e_76(pixel_pred.clamp(0, 1), target_color)

        if debug_grads:
            pgrad = palette_param.grad
            pmag = pgrad.abs().mean().item() if pgrad is not None else None
            sgrad = shs_param.grad if is_full else None
            smag = sgrad.abs().mean().item() if sgrad is not None else None
            print(f"    [debug] palette.grad={pmag}  shs.grad={smag}")

        # Freeze black/white in all modes
        if palette_param.grad is not None:
            with torch.no_grad():
                palette_param.grad[black_idx] = 0
                palette_param.grad[white_idx] = 0

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        pixel_v   = pixel_loss.item()
        sparse_v  = sparsity_loss.item()
        sh_sparse_v = sh_sparsity_loss.item()
        total_v   = loss.item()
        history['pixel_loss'].append(pixel_v)
        history['sparsity_loss'].append(sparse_v)
        history['sh_sparsity_loss'].append(sh_sparse_v)
        history['total_loss'].append(total_v)
        history['delta_e'].append(de)
        final_iter = it + 1

        if (it % 25 == 0 or it == max_iters - 1
                or pixel_v < tolerance
                or (jnd_threshold > 0 and de < jnd_threshold)):
            print(f"  iter {it:4d}  pixel {pixel_v:.6f}  ΔE {de:5.2f}  "
                  f"L21_p {sparse_v:.4f}  L21_sh {sh_sparse_v:.4f}  "
                  f"total {total_v:.6f}  pred=("
                  f"{int(image[py,px,0].item()*255):3d}, "
                  f"{int(image[py,px,1].item()*255):3d}, "
                  f"{int(image[py,px,2].item()*255):3d})")

        if pixel_v < tolerance:
            converged_reason = f"pixel L2 {pixel_v:.6f} < {tolerance}"
            break
        if jnd_threshold > 0 and de < jnd_threshold:
            converged_reason = f"ΔE {de:.2f} < JND {jnd_threshold}"
            break

    if converged_reason:
        print(f"  Converged at iter {final_iter - 1} ({converged_reason})")
    else:
        print(f"  Reached max_iters={max_iters} without converging")

    wall_time = time.time() - t0
    h, rem = divmod(wall_time, 3600); m, s = divmod(rem, 60)
    print(f"  Fine-tune done in {int(h):02d}:{int(m):02d}:{s:.2f}s  "
          f"({final_iter} iterations, {wall_time/max(final_iter,1)*1000:.1f}ms/iter)")

    with torch.no_grad():
        delta_p = palette_param.detach() - palette_init
        row_norms_p = torch.norm(delta_p, dim=1).cpu().numpy()
    print(f"  Per-entry palette change (L2 distance from init):")
    for i, d in enumerate(row_norms_p):
        marker = "  <-- changed" if d > 0.01 else ""
        bw_marker = ""
        if i == black_idx:
            bw_marker = "  [black, FROZEN]"
        elif i == white_idx:
            bw_marker = "  [white, FROZEN]"
        rgb_init  = (palette_init[i] * 255).round().int().cpu().numpy()
        rgb_final = (palette_param[i].detach() * 255).round().int().cpu().numpy()
        print(f"    [{i}] {rgb_init} -> {rgb_final}  "
              f"|delta|={d:.4f}{marker}{bw_marker}")

    sh_change_summary = None
    if is_full:
        with torch.no_grad():
            delta_sh = shs_param.detach() - shs_init
            row_norms_sh = torch.norm(delta_sh, dim=1).cpu().numpy()
        n_total = row_norms_sh.shape[0]
        n_001 = int((row_norms_sh > 0.001).sum())
        n_01  = int((row_norms_sh > 0.01).sum())
        n_1   = int((row_norms_sh > 0.1).sum())
        print(f"  SH change summary ({n_total:,} Gaussians):")
        print(f"    |delta| > 0.001: {n_001:,} ({100.*n_001/n_total:.1f}%)")
        print(f"    |delta| > 0.01:  {n_01:,} ({100.*n_01/n_total:.1f}%)")
        print(f"    |delta| > 0.1:   {n_1:,} ({100.*n_1/n_total:.1f}%)")
        print(f"    mean |delta|: {row_norms_sh.mean():.4f}, "
              f"max |delta|: {row_norms_sh.max():.4f}")
        sh_change_summary = {
            'n_total': n_total,
            'n_changed_above_0.001': n_001,
            'n_changed_above_0.01':  n_01,
            'n_changed_above_0.1':   n_1,
            'mean_delta_norm': float(row_norms_sh.mean()),
            'max_delta_norm':  float(row_norms_sh.max()),
        }

    ckpt['palette'] = palette_param.detach()
    ckpt['shs']     = shs_param.detach()

    return {
        'mode': mode,
        'wall_time_s': wall_time,
        'iters': final_iter,
        'ms_per_iter': wall_time / max(final_iter, 1) * 1000,
        'converged_reason': converged_reason,
        'history': history,
        'final_pixel_loss':       history['pixel_loss'][-1] if history['pixel_loss'] else None,
        'final_delta_e':          history['delta_e'][-1] if history['delta_e'] else None,
        'final_sparsity':         history['sparsity_loss'][-1] if history['sparsity_loss'] else None,
        'final_sh_sparsity':      history['sh_sparsity_loss'][-1] if history['sh_sparsity_loss'] else None,
        'final_total_loss':       history['total_loss'][-1] if history['total_loss'] else None,
        'palette_delta_per_entry': row_norms_p.tolist(),
        'sh_change_summary':       sh_change_summary,
        'black_idx': black_idx, 'white_idx': white_idx,
    }, palette_init


# ---------------------------------------------------------------------------
# Saving (npz + mlp + json)
# ---------------------------------------------------------------------------

def save_finetuned_model(out_npz, ckpt, mode_log, chunk=200_000):
    pws   = ckpt['pws']
    field = ckpt['field']
    palette = ckpt['palette']

    field.eval()
    with torch.no_grad():
        weights_chunks = []
        for i in range(0, pws.shape[0], chunk):
            weights_chunks.append(field(pws[i:i+chunk]))
        weights = torch.cat(weights_chunks, dim=0).cpu().numpy()

    np.savez(
        out_npz,
        pws     = pws.detach().cpu().numpy(),
        shs     = ckpt['shs'].detach().cpu().numpy(),
        palette = palette.detach().cpu().numpy(),
        weights = weights,
        rots    = ckpt['rots'].detach().cpu().numpy(),
        scales  = ckpt['scales'].detach().cpu().numpy(),
        alphas  = ckpt['alphas'].detach().cpu().numpy().squeeze(),
    )
    mlp_path = out_npz.replace(".npz", "_mlp.pt")
    torch.save(field.state_dict(), mlp_path)

    log_path = out_npz.replace(".npz", "_log.json")
    with open(log_path, 'w') as f:
        json.dump(mode_log, f, indent=2)

    return out_npz, mlp_path, log_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(args.seed)
    device = 'cuda'

    focal_scale = args.focal_scale if args.focal_scale is not None else args.resize
    mlp_path = args.mlp or args.gs.replace(".npz", "_mlp.pt")
    os.makedirs(args.out, exist_ok=True)

    px, py = (int(x) for x in args.pixel.split(","))
    target_rgb = [int(x) for x in args.target_rgb.split(",")]
    if len(target_rgb) != 3:
        raise ValueError(f"--target_rgb must be 'R,G,B', got '{args.target_rgb}'")
    marker_color = parse_rgb_str(args.marker_color)
    target_color_norm = np.array(target_rgb, dtype=np.float32) / 255.0
    view_indices = parse_view_range(args.view_range)

    with open(args.cam) as f:
        cameras = json.load(f)
    if args.view < 0 or args.view >= len(cameras):
        raise ValueError(f"--view {args.view} out of range [0,{len(cameras)-1}]")
    cam = Camera(cameras[args.view], args.resize, focal_scale, device)
    print(f"Click view: {args.view} ({cam.name}) "
          f"resolution {cam.width}x{cam.height}")
    if view_indices is not None:
        print(f"View range to render with finetuned model: "
              f"{view_indices[0]}..{view_indices[-1]} ({len(view_indices)} views)")

    if not (0 <= px < cam.width and 0 <= py < cam.height):
        raise ValueError(f"--pixel ({px},{py}) outside image "
                         f"({cam.width}x{cam.height})")

    scene = os.path.basename(args.gs).replace("-pg.npz", "").replace(".npz", "")

    # Always save the target color swatch (input spec)
    target_swatch_path = os.path.join(args.out, f"{scene}-pixel_target.png")
    save_pixel_swatch(target_color_norm, target_swatch_path, side=args.swatch_size)
    print(f"Target color swatch -> {target_swatch_path}")

    # Save before-edit preview (with click marker) and pixel-before swatch
    if args.save_preview:
        ckpt0 = load_checkpoint(args.gs, mlp_path, args.num_palette, device)
        ckpt0['field'].eval()
        with torch.no_grad():
            weights0 = ckpt0['field'](ckpt0['pws'])
            img_before = render_view_autograd(
                ckpt0['pws'], ckpt0['shs'], ckpt0['alphas'],
                ckpt0['scales'], ckpt0['rots'],
                ckpt0['palette'], weights0, cam)
        img_before_u8 = (img_before.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

        before_path = os.path.join(args.out, f"{scene}-before.png")
        save_view_with_marker(
            img_before_u8, (px, py), before_path,
            marker_radius=args.marker_radius, marker_color=marker_color)
        cur = img_before[py, px].clamp(0, 1)
        print(f"Before fine-tune: pixel({px},{py}) = RGB("
              f"{int(cur[0].item()*255)}, {int(cur[1].item()*255)}, "
              f"{int(cur[2].item()*255)})")
        print(f"  Preview (with marker) -> {before_path}")

        pixel_before_path = os.path.join(args.out, f"{scene}-pixel_before.png")
        save_pixel_swatch(cur, pixel_before_path, side=args.swatch_size)
        print(f"  Pixel-before swatch   -> {pixel_before_path}")

        del ckpt0, weights0, img_before
        torch.cuda.empty_cache()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        if mode not in VALID_MODES:
            print(f"  WARNING: unknown mode '{mode}' (valid: {VALID_MODES}), skipping")
            continue

        ckpt = load_checkpoint(args.gs, mlp_path, args.num_palette, device)

        log, palette_init = finetune(
            ckpt, cam,
            target_pixel=(px, py),
            target_rgb=target_rgb,
            mode=mode,
            max_iters=args.max_iters,
            tolerance=args.tolerance,
            jnd_threshold=args.jnd_threshold,
            lr_palette=args.lr_palette,
            lr_sh=args.lr_sh,
            lr_mlp=args.lr_mlp,
            lambda_sparsity=args.lambda_sparsity,
            lambda_sh_sparsity=args.lambda_sh_sparsity,
            patch_radius=args.patch_radius,
            debug_grads=args.debug_grads,
        )
        log['target'] = {
            'view': args.view, 'pixel': [px, py], 'target_rgb': target_rgb,
            'patch_radius': args.patch_radius,
        }
        log['source_checkpoint']  = args.gs
        log['lambda_sparsity']    = args.lambda_sparsity
        log['lambda_sh_sparsity'] = args.lambda_sh_sparsity
        log['jnd_threshold']      = args.jnd_threshold
        log['tolerance']          = args.tolerance

        # --- Save model + json ------------------------------------------
        out_npz = os.path.join(args.out, f"{scene}-pg-finetuned-{mode}.npz")
        npz, mlp, log_p = save_finetuned_model(out_npz, ckpt, log)
        print(f"  -> {npz}")
        print(f"     {mlp}")
        print(f"     {log_p}")

        # --- Save palettes as separate PNGs -----------------------------
        init_swatch_path = out_npz.replace(".npz", "_palette_init.png")
        opt_swatch_path  = out_npz.replace(".npz", "_palette_optimized.png")
        save_palette_swatch(palette_init,    init_swatch_path)
        save_palette_swatch(ckpt['palette'], opt_swatch_path)
        print(f"     {init_swatch_path}  (initial palette)")
        print(f"     {opt_swatch_path}  (optimized palette)")

        # --- After-edit preview + after-pixel swatch (click view only) --
        if args.save_preview:
            ckpt['field'].eval()
            with torch.no_grad():
                weights = ckpt['field'](ckpt['pws'])
                img_after = render_view_autograd(
                    ckpt['pws'], ckpt['shs'], ckpt['alphas'],
                    ckpt['scales'], ckpt['rots'],
                    ckpt['palette'], weights, cam)
            img_after_u8 = (img_after.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

            after_path = os.path.join(args.out, f"{scene}-after-{mode}.png")
            save_view_with_marker(
                img_after_u8, (px, py), after_path,
                marker_radius=args.marker_radius, marker_color=marker_color)
            cur = img_after[py, px].clamp(0, 1)
            print(f"  After fine-tune ({mode}): pixel({px},{py}) = RGB("
                  f"{int(cur[0].item()*255)}, {int(cur[1].item()*255)}, "
                  f"{int(cur[2].item()*255)})")
            print(f"     Preview (with marker) -> {after_path}")

            pixel_after_path = out_npz.replace(".npz", "_pixel_after.png")
            save_pixel_swatch(cur, pixel_after_path, side=args.swatch_size)
            print(f"     Pixel-after swatch    -> {pixel_after_path}")

            mode_target_path = out_npz.replace(".npz", "_pixel_target.png")
            save_pixel_swatch(target_color_norm, mode_target_path, side=args.swatch_size)
            print(f"     Pixel-target swatch   -> {mode_target_path}")

        # --- Render the finetuned model across view_range ---------------
        if view_indices is not None:
            views_folder = out_npz.replace(".npz", "_views")
            print(f"  Rendering finetuned model across "
                  f"{len(view_indices)} views to {views_folder}/ ...")
            t_views = time.time()
            saved = render_finetuned_views(
                ckpt, cameras, view_indices,
                args.resize, focal_scale, views_folder, device)
            elapsed_views = time.time() - t_views
            print(f"     {len(saved)} views saved in "
                  f"{elapsed_views:.2f}s ({elapsed_views/max(len(saved),1)*1000:.1f}ms/view)")

        del ckpt
        torch.cuda.empty_cache()

    print("\nAll fine-tunes complete.")
    print(f"Outputs in {args.out}/")
    for mode in modes:
        log_p = os.path.join(args.out, f"{scene}-pg-finetuned-{mode}_log.json")
        if os.path.exists(log_p):
            with open(log_p) as f:
                log = json.load(f)
            line = (f"  {mode}:  {log['wall_time_s']:.2f}s "
                    f"({log['iters']} iters, "
                    f"{log['ms_per_iter']:.1f}ms/iter, "
                    f"pixel {log['final_pixel_loss']:.6f}, "
                    f"ΔE {log['final_delta_e']:.2f}, "
                    f"L21_p {log['final_sparsity']:.4f}")
            if log.get('sh_change_summary'):
                ssh = log['sh_change_summary']
                line += (f", SH changed >0.01: "
                         f"{ssh['n_changed_above_0.01']}/{ssh['n_total']}")
            line += ")"
            print(line)


if __name__ == "__main__":
    main()