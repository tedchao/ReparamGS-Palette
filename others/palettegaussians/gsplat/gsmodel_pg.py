"""
PaletteGaussian Stage 1: scene reconstruction with palette decomposition.

Lives inside the `gsplat` package; uses relative imports for sibling modules.

Design (Sec. 3.2 of the paper):
  - Each Gaussian's color  c_i = c_i^d + c_i^s
  - Diffuse:  c_i^d = sum_j  w_i^j * p_j     (palette decomposition)
  - Specular: c_i^s = SH(view_dir)            (low-order spherical harmonics)
  - Palette weights w_i = Phi(Psi(mu_i))      where Psi = multi-res hash, Phi = small MLP
  - Palette P = {p_1, ..., p_k} is global, learnable, shared across all Gaussians.

Anti-collapse: paper has no mechanism preventing palette entries from drifting
to identical colors during training. We add a hinge-style repulsion loss that
keeps every pair at least `min_dist` apart in RGB space.

The CUDA splatting backend (gsplatcu) is reused via a custom autograd Function.
"""

import torch
import torch.nn as nn
import numpy as np

import gsplatcu as gsc
from .utils import *
from .palette_init import *
from .simplepalettes import *


# ---------------------------------------------------------------------------
# Hash encoding + decoder MLP
# ---------------------------------------------------------------------------

try:
    import tinycudann as tcnn
    _HAS_TCNN = True
except ImportError:
    _HAS_TCNN = False


class HashWeightField(nn.Module):
    """
    Spatial field that maps Gaussian center mu in R^3  ->  palette weights w in R^k.

    Implements   w_i = Phi(Psi(mu_i))   from Eq. (4).

    Psi: multi-resolution hash encoding (Mueller et al., NGP) when tinycudann
         is available; pure-PyTorch Fourier-feature fallback otherwise.
    Phi: small MLP, depth 3, width 64, ReLU intermediate, sigmoid output
         (matches Sec. 4.1 "Training Details").

    Sigmoid output (not softmax). The diffuse formulation
        c_i^d = sum_j w_i^j p_j
    does NOT require weights to sum to 1; the sparsity regularizer (Eq. 11)
    shapes the distribution. Softmax would over-constrain and change the
    meaning of Eq. 11.
    """

    def __init__(self, num_palette, scene_aabb, mlp_width=64, mlp_depth=3,
                 num_levels=16, base_res=16, max_res=2048, log2_hashmap_size=19,
                 features_per_level=2):
        super().__init__()
        self.num_palette = num_palette
        # AABB used to normalize positions to [0, 1]^3 before hashing.
        self.register_buffer('aabb_min', scene_aabb[0].clone())
        self.register_buffer('aabb_max', scene_aabb[1].clone())

        if _HAS_TCNN:
            growth = float(np.exp((np.log(max_res) - np.log(base_res)) / max(num_levels - 1, 1)))
            self.encoder = tcnn.Encoding(
                n_input_dims=3,
                encoding_config={
                    "otype": "HashGrid",
                    "n_levels": num_levels,
                    "n_features_per_level": features_per_level,
                    "log2_hashmap_size": log2_hashmap_size,
                    "base_resolution": base_res,
                    "per_level_scale": growth,
                },
            )
            enc_dim = num_levels * features_per_level
        else:
            self._freqs = 2.0 ** torch.arange(10).float()
            enc_dim = 3 + 3 * 2 * len(self._freqs)
            self.encoder = None

        layers = []
        in_dim = enc_dim
        for _ in range(mlp_depth - 1):
            layers += [nn.Linear(in_dim, mlp_width), nn.ReLU(inplace=True)]
            in_dim = mlp_width
        layers += [nn.Linear(in_dim, num_palette), nn.Sigmoid()]
        self.mlp = nn.Sequential(*layers)

    def _normalize(self, xyz):
        return torch.clamp((xyz - self.aabb_min) / (self.aabb_max - self.aabb_min + 1e-8),
                           min=0.0, max=1.0)

    def _fourier_encode(self, xyz):
        freqs = self._freqs.to(xyz.device)
        x = xyz.unsqueeze(-1) * freqs                              # (N,3,F)
        sincos = torch.cat([torch.sin(x * np.pi), torch.cos(x * np.pi)], dim=-1)
        return torch.cat([xyz, sincos.flatten(1)], dim=-1)

    def forward(self, xyz):
        x = self._normalize(xyz)
        if self.encoder is not None:
            feats = self.encoder(x).float()
        else:
            feats = self._fourier_encode(x)
        return self.mlp(feats)  # (N, K) in [0,1]


# ---------------------------------------------------------------------------
# Custom autograd Function wrapping the CUDA splatting kernels.
# ---------------------------------------------------------------------------

class GSFunction(torch.autograd.Function):
    """
    Splats both the full color image and the diffuse-only image so the dual
    color loss in Eq. (12) gets clean gradients on both branches.
    """

    @staticmethod
    def forward(ctx, pws, shs, palette, weights, alphas, scales, rots, us, cam):
        us, pcs, depths, du_dpcs = gsc.project(
            pws, cam.Rcw, cam.tcw, cam.fx, cam.fy, cam.cx, cam.cy, True)

        cov3ds, dcov3d_drots, dcov3d_dscales = gsc.computeCov3D(rots, scales, depths, True)

        cov2ds, dcov2d_dcov3ds, dcov2d_dpcs = gsc.computeCov2D(
            cov3ds, pcs, cam.Rcw, depths, cam.fx, cam.fy, cam.width, cam.height, True)

        colors_spec, dcolors_spec_dshs, dcolors_spec_dpws = gsc.sh2Color_2nd(shs, pws, cam.twc, True)

        colors_diff = weights @ palette
        colors = colors_diff + colors_spec

        cinv2ds, areas, dcinv2d_dcov2ds = gsc.inverseCov2D(cov2ds, depths, True)

        image, contrib, final_tau, patch_range, gsid_per_patch = gsc.splat(
            cam.height, cam.width, 3, us, cinv2ds, alphas, depths, colors, areas)

        image_diff, contrib_d, final_tau_d, patch_range_d, gsid_per_patch_d = gsc.splat(
            cam.height, cam.width, 3, us, cinv2ds, alphas, depths, colors_diff, areas)

        ctx.cam = cam
        ctx.save_for_backward(
            us, cinv2ds, alphas, palette, weights,
            depths, colors, colors_diff,
            contrib, final_tau, patch_range, gsid_per_patch,
            contrib_d, final_tau_d, patch_range_d, gsid_per_patch_d,
            dcinv2d_dcov2ds, dcov2d_dcov3ds, dcov3d_drots, dcov3d_dscales,
            dcolors_spec_dshs, du_dpcs, dcov2d_dpcs, dcolors_spec_dpws,
        )
        return image, image_diff, depths > 0.2

    @staticmethod
    def backward(ctx, dloss_dimage, dloss_dimage_diff, _unused):
        cam = ctx.cam
        (us, cinv2ds, alphas, palette, weights,
         depths, colors, colors_diff,
         contrib, final_tau, patch_range, gsid_per_patch,
         contrib_d, final_tau_d, patch_range_d, gsid_per_patch_d,
         dcinv2d_dcov2ds, dcov2d_dcov3ds, dcov3d_drots, dcov3d_dscales,
         dcolors_spec_dshs, du_dpcs, dcov2d_dpcs, dcolors_spec_dpws) = ctx.saved_tensors

        dL_dus_1, dL_dcinv_1, dL_dalpha_1, dL_dcolors = gsc.splatB(
            cam.height, cam.width, 3, us, cinv2ds, alphas, depths, colors,
            contrib, final_tau, patch_range, gsid_per_patch, dloss_dimage)

        dL_dus_2, dL_dcinv_2, dL_dalpha_2, dL_dcolors_diff = gsc.splatB(
            cam.height, cam.width, 3, us, cinv2ds, alphas, depths, colors_diff,
            contrib_d, final_tau_d, patch_range_d, gsid_per_patch_d, dloss_dimage_diff)

        dL_dus = dL_dus_1 + dL_dus_2
        dL_dcinv = dL_dcinv_1 + dL_dcinv_2
        dL_dalpha = dL_dalpha_1 + dL_dalpha_2

        dL_dcolors_2d = dL_dcolors.squeeze(1)
        dL_dcolors_diff_2d = dL_dcolors_diff.squeeze(1)
        dL_dcd = dL_dcolors_2d + dL_dcolors_diff_2d

        # c_d = W @ P
        dL_dweights = dL_dcd @ palette.T
        dL_dpalette = weights.T @ dL_dcd

        dL_dcov2ds = dL_dcinv @ dcinv2d_dcov2ds
        dL_drots = dL_dcov2ds @ dcov2d_dcov3ds @ dcov3d_drots
        dL_dscales = dL_dcov2ds @ dcov2d_dcov3ds @ dcov3d_dscales

        dL_dshs = (dL_dcolors.permute(0, 2, 1) @ dcolors_spec_dshs).permute(0, 2, 1).squeeze()
        dL_dshs = dL_dshs.reshape(dL_dshs.shape[0], -1)

        dpc_dpws = cam.Rcw
        dL_dpws = dL_dus @ du_dpcs @ dpc_dpws \
                + dL_dcolors @ dcolors_spec_dpws \
                + dL_dcov2ds @ dcov2d_dpcs @ dpc_dpws

        return (dL_dpws.squeeze(),
                dL_dshs,
                dL_dpalette,
                dL_dweights,
                dL_dalpha.squeeze().unsqueeze(1),
                dL_dscales.squeeze(),
                dL_drots.squeeze(),
                dL_dus.squeeze(),
                None)


# ---------------------------------------------------------------------------
# Training-parameter setup
# ---------------------------------------------------------------------------

def get_training_params(gs_set, sh_order, num_palette):
    """
    Build the dict of trainable Gaussian parameters and the matching Adam
    parameter groups. The hash field + MLP parameters are owned by GSModel
    itself; the training script adds them to the optimizer separately.
    """
    gs = gs_set.gs

    pws = torch.from_numpy(gs['pw']).float().cuda().requires_grad_()
    rots_raw = torch.from_numpy(gs['rot']).float().cuda().requires_grad_()
    scales_raw = get_scales_raw(
        torch.from_numpy(gs['scale']).float().cuda()).requires_grad_()
    alphas_raw = get_alphas_raw(
        torch.from_numpy(gs['alpha'][:, np.newaxis]).float().cuda()).requires_grad_()

    # Specular SH: kernel sh2Color_2nd expects (N, 15) — 5 coeffs/channel,
    # only the L=2 SH band. Palette owns DC; no L=1 in this kernel.
    shs = 1e-3 * torch.randn(gs['sh'].shape[0], 15, device='cuda').float()
    shs = shs.requires_grad_()

    # Initial palette: 3 well-spread anchor views fed to convex-hull
    # simplification. Empirically gives cleaner init than feeding all views
    # (which contaminates the hull with sensor / compression noise).
    view_dirs = get_view_directions(gs_set)
    anchor_views = select_3_anchor_views(view_dirs)
    palette_init = get_initial_palette(gs_set, anchor_views, palette_size=num_palette)

    unique_colors = torch.unique(palette_init, dim=0)
    while unique_colors.shape[0] < num_palette:
        missing = num_palette - unique_colors.shape[0]
        unique_colors = torch.cat([unique_colors, torch.rand(missing, 3, device='cuda')], dim=0)
        unique_colors = torch.unique(unique_colors, dim=0)
    palette_init = unique_colors[:num_palette]

    print('Initial Palette (RGB 0-255):\n', (palette_init * 255.).cpu().numpy())
    save_image_to_file(
        np.clip(0, 255, palette2swatch(palette_init.cpu().numpy()) * 255.).astype(np.uint8),
        'init_palette.png', clobber=True)

    palette_clamped = torch.clamp(palette_init, 1e-6, 1.0 - 1e-6)
    palette_raw = torch.logit(palette_clamped).requires_grad_()

    params = {
        "pws":         pws,
        "shs":         shs,
        "palette_raw": palette_raw,
        "alphas_raw":  alphas_raw,
        "scales_raw":  scales_raw,
        "rots_raw":    rots_raw,
    }
    adam_params = [
        {"params": [pws],         "lr": 0.001, "name": "pws"},
        {"params": [shs],         "lr": 0.005, "name": "shs"},
        {"params": [palette_raw], "lr": 0.008, "name": "palette_raw"},
        {"params": [alphas_raw],  "lr": 0.05,  "name": "alphas_raw"},
        {"params": [scales_raw],  "lr": 0.005, "name": "scales_raw"},
        {"params": [rots_raw],    "lr": 0.001, "name": "rots_raw"},
    ]
    return params, adam_params


# ---------------------------------------------------------------------------
# Optimizer bookkeeping (clone / split / prune)
# ---------------------------------------------------------------------------

_PER_GAUSSIAN_NAMES = {"pws", "shs", "alphas_raw", "scales_raw", "rots_raw"}


def update_params(optimizer, params, new_params):
    for group in optimizer.param_groups:
        if group['name'] not in _PER_GAUSSIAN_NAMES:
            continue
        param_new = new_params[group["name"]]
        state = optimizer.state.get(group['params'][0], None)
        if state is not None:
            state["exp_avg"] = torch.cat(
                (state["exp_avg"], torch.zeros_like(param_new)), dim=0)
            state["exp_avg_sq"] = torch.cat(
                (state["exp_avg_sq"], torch.zeros_like(param_new)), dim=0)
            del optimizer.state[group['params'][0]]
            group["params"][0] = nn.Parameter(
                torch.cat((group["params"][0], param_new), dim=0).requires_grad_(True))
            optimizer.state[group['params'][0]] = state
        else:
            group["params"][0] = nn.Parameter(
                torch.cat((group["params"][0], param_new), dim=0).requires_grad_(True))
        params[group["name"]] = group["params"][0]


def prune_params(optimizer, params, mask):
    for group in optimizer.param_groups:
        if group['name'] not in _PER_GAUSSIAN_NAMES:
            continue
        state = optimizer.state.get(group['params'][0], None)
        if state is not None:
            state["exp_avg"] = state["exp_avg"][mask]
            state["exp_avg_sq"] = state["exp_avg_sq"][mask]
            del optimizer.state[group['params'][0]]
            group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
            optimizer.state[group['params'][0]] = state
        else:
            group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
        params[group["name"]] = group["params"][0]


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class GSModel(nn.Module):
    """
    Stage 1 model: scene reconstruction with palette decomposition.

    Owns:
      - the hash-grid + decoder MLP (HashWeightField),
      - densification / pruning bookkeeping,
      - the position learning-rate scheduler.
    """

    def __init__(self, scene_size, max_steps, num_palette=5, sh_order=2,
                 scene_aabb=None):
        super().__init__()
        self.num_palette = num_palette
        self.sh_order = sh_order

        if scene_aabb is None:
            scene_aabb = torch.tensor([[-1., -1., -1.], [1., 1., 1.]], device='cuda')
        self.weight_field = HashWeightField(num_palette, scene_aabb).cuda()

        self.cunt = None
        self.grad_accum = None
        self.cam = None
        self.grad_threshold = 3e-8
        self.scale_threshold = 0.01 * scene_size
        self.alpha_threshold = 0.001
        self.big_threshold = 0.1 * scene_size
        self.reset_alpha_val = 0.01

        self.iteration = 0
        self.pws_lr_scheduler = get_expon_lr_func(
            lr_init=1e-4 * scene_size, lr_final=1e-6 * scene_size,
            lr_delay_mult=0.01, max_steps=max_steps)

    def forward(self, pws, shs, palette_raw, alphas_raw, scales_raw, rots_raw, cam):
        self.cam = cam
        self.us = torch.zeros([pws.shape[0], 2], dtype=torch.float32,
                              device='cuda', requires_grad=True)

        alphas = get_alphas(alphas_raw)
        scales = get_scales(scales_raw)
        rots = get_rots(rots_raw)

        palette = get_palette(palette_raw)
        weights = self.weight_field(pws)

        image, image_diff, self.mask = GSFunction.apply(
            pws, shs, palette, weights, alphas, scales, rots, self.us, cam)
        return image, image_diff, palette, weights

    def update_density_info(self):
        dloss_dus = self.us.grad
        with torch.no_grad():
            grad = torch.norm(dloss_dus, dim=-1, keepdim=True)
            if self.cunt is None:
                self.grad_accum = grad
                self.cunt = self.mask.to(torch.int32)
            else:
                self.cunt += self.mask
                self.grad_accum[self.mask] += grad[self.mask]
        del self.us.grad
        del self.mask

    def update_gaussian_density(self, params, optimizer):
        small_alpha = params["alphas_raw"].squeeze() < get_alphas_raw(self.alpha_threshold)
        big_scale = torch.max(params["scales_raw"], axis=1)[0] > get_scales_raw(self.big_threshold)
        prune_mask = torch.logical_or(small_alpha, big_scale)
        keep_mask = torch.logical_not(prune_mask)
        prune_params(optimizer, params, keep_mask)

        grads = self.grad_accum.squeeze()[keep_mask] / self.cunt[keep_mask]
        grads[grads.isnan()] = 0.0

        pws = params["pws"]
        shs = params["shs"]
        alphas = get_alphas(params["alphas_raw"])
        scales = get_scales(params["scales_raw"])
        rots = get_rots(params["rots_raw"])

        sel_grad = grads >= self.grad_threshold
        sel_small = torch.max(scales, axis=1)[0] <= self.scale_threshold
        sel_clone = torch.logical_and(sel_grad, sel_small)
        sel_split = torch.logical_and(sel_grad, torch.logical_not(sel_small))

        pws_c, shs_c = pws[sel_clone], shs[sel_clone]
        alphas_c, scales_c, rots_c = alphas[sel_clone], scales[sel_clone], rots[sel_clone]

        rots_s = rots[sel_split]
        stds = scales[sel_split]
        means = torch.zeros((rots_s.size(0), 3), device='cuda')
        samples = torch.normal(mean=means, std=stds)
        pws_s = pws[sel_split] + rotate_vector_by_quaternion(rots_s, samples)
        scales[sel_split] = scales[sel_split] / 1.6
        scales_s = scales[sel_split]
        alphas_s, shs_s = alphas[sel_split], shs[sel_split]

        new_params = {
            "pws":        torch.cat([pws_c, pws_s]),
            "shs":        torch.cat([shs_c, shs_s]),
            "alphas_raw": get_alphas_raw(torch.cat([alphas_c, alphas_s])),
            "scales_raw": get_scales_raw(torch.cat([scales_c, scales_s])),
            "rots_raw":   torch.cat([rots_c, rots_s]),
        }
        update_params(optimizer, params, new_params)

        print("---- densification ----")
        print(f"  pruned: {int(prune_mask.sum())}  cloned: {int(sel_clone.sum())}  "
              f"split: {int(sel_split.sum())}  total: {params['pws'].shape[0]}")
        print("-----------------------")
        self.grad_accum = None
        self.cunt = None

    def reset_alpha(self, params, optimizer):
        reset_raw = get_alphas_raw(self.reset_alpha_val)
        mask = params['alphas_raw'] > reset_raw
        params['alphas_raw'][mask] = torch.ones_like(params['alphas_raw'])[mask] * reset_raw
        alpha_grp = next(g for g in optimizer.param_groups if g["name"] == "alphas_raw")
        state = optimizer.state.get(alpha_grp['params'][0], None)
        if state is not None:
            state["exp_avg"] = torch.zeros_like(params['alphas_raw'])
            state["exp_avg_sq"] = torch.zeros_like(params['alphas_raw'])
            del optimizer.state[alpha_grp['params'][0]]
            optimizer.state[alpha_grp['params'][0]] = state

    def update_pws_lr(self, optimizer):
        lr = self.pws_lr_scheduler(self.iteration)
        next(g for g in optimizer.param_groups if g["name"] == "pws")['lr'] = lr
        self.iteration += 1


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def weights_sparsity_loss_pg(weights):
    """
    Eq. (11):  L_sp = ( sum_j w_j ) / ( sum_j w_j^2 ) - 1

    For non-negative w, this is minimized (= 0) when one weight equals
    sum(w) and the rest are 0 (one-hot). Pushes weights toward sparsity.
    """
    eps = 1e-8
    num = weights.sum(dim=1)
    den = (weights ** 2).sum(dim=1) + eps
    return (num / den - 1.0).mean()


def palette_repulsion_loss_pg(palette, min_dist=0.3):
    """
    Hinge-style anti-collapse loss for the global palette.

    Penalizes pairs of palette entries closer than `min_dist` in RGB L2 space.
    Zero gradient when entries are well-separated, quadratic cost otherwise.

    Addresses a gap in the paper's formulation: there's no explicit
    anti-collapse term, and we observe palette entries drifting to identical
    colors during training (e.g. on truck, two reds collapsed to (255,0,0)
    and (255,0,2) — distance 0.0090 in [0,1] space).

    palette : (K, 3) tensor in [0,1]
    min_dist: minimum RGB L2 distance between any two entries
              (default 0.15; ~38 in 0-255 units, perceptually distinct)
    """
    K = palette.shape[0]
    if K < 2:
        return torch.zeros((), device=palette.device)
    diffs = palette.unsqueeze(0) - palette.unsqueeze(1)        # (K, K, 3)
    dists = diffs.norm(dim=-1)                                 # (K, K)
    mask = ~torch.eye(K, dtype=torch.bool, device=palette.device)
    too_close = (min_dist - dists[mask]).clamp(min=0.0)        # hinge
    return too_close.pow(2).mean()


def image_loss_pg(image, image_diff, image_gt, lambda_dssim=0.2):
    """
    Eq. (12) + Eq. (13):
       L_color = || C_gt - C_render ||_2^2 + || C_gt - C_d ||_2^2
       L = (1 - lambda_dssim) * L_color + lambda_dssim * L_DSSIM
    DSSIM is computed on the full rendered image only.
    """
    from .pytorch_ssim import ssim
    l2_full = ((image_gt - image) ** 2).mean()
    l2_diff = ((image_gt - image_diff) ** 2).mean()
    l_color = l2_full + l2_diff
    l_dssim = 1.0 - ssim(image.unsqueeze(0).permute(0, 3, 1, 2),
                         image_gt.unsqueeze(0).permute(0, 3, 1, 2))
    return (1.0 - lambda_dssim) * l_color + lambda_dssim * l_dssim


def compute_scene_aabb(pws, padding=0.1):
    """Axis-aligned bounding box of a point cloud, with relative padding."""
    mn = pws.min(dim=0).values
    mx = pws.max(dim=0).values
    extent = mx - mn
    mn = mn - padding * extent
    mx = mx + padding * extent
    return torch.stack([mn, mx], dim=0)