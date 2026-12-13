import torch
from torchvision.utils import save_image
import numpy as np
import gsplatcu as gsc
from gsplat.utils import *
from gsplat.palette_init import *
from gsplat.simplepalettes import *

from skimage.color import lab2rgb, rgb2lab

torch.autograd.set_detect_anomaly(True)

# Tiny MLP for neural bases (view direction → neural bases)
class NeuralBasisMLP(torch.nn.Module):
    def __init__(self, num_bases=8, num_palette=5):
        super().__init__()
        self.num_bases = num_bases
        self.num_palette = num_palette
        
        # Lightweight MLP: view direction (3) → neural bases (num_bases)
        # Each basis will be broadcast across all palette colors
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3, 64),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(64, 64),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(64, num_bases * num_palette)
        )
        
    def forward(self, view_dirs):
        """
        view_dirs: (N, 3) normalized view directions
        returns: (N, num_bases, num_palette) neural bases
        """
        output = self.net(view_dirs)  # (N, num_bases * num_palette)
        return output.reshape(-1, self.num_bases, self.num_palette)


def normalize_lab(lab_image):
    """Normalize LAB to [0, 1] range"""
    L = lab_image[..., 0] / 100.0
    A = (lab_image[..., 1] + 128.0) / 255.0
    B = (lab_image[..., 2] + 128.0) / 255.0
    return np.stack([L, A, B], axis=-1)

def unnormalize_lab(lab_normalized):
    """Convert [0, 1] LAB back to standard LAB range"""
    L = lab_normalized[..., 0] * 100.0
    A = lab_normalized[..., 1] * 255.0 - 128.0
    B = lab_normalized[..., 2] * 255.0 - 128.0
    return torch.stack([L, A, B], dim=-1)


class GSFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        pws,
        palette_lab,  # (num_palette, 3) in normalized LAB [0,1]
        alphas_palette,  # (N, num_palette) alpha blending opacities
        delta_A,  # (N, num_palette) chromaticity offsets
        delta_B,  # (N, num_palette) chromaticity offsets
        delta_L,  # (N, num_palette) lightness offsets (view-dependent)
        alphas_gaussian,  # (N, 1) Gaussian splatting opacities
        scales,
        rots,
        us,
        cam,
        num_palette
    ):
        # Step 1: Project to camera
        us, pcs, depths, du_dpcs = gsc.project(
            pws, cam.Rcw, cam.tcw, cam.fx, cam.fy, cam.cx, cam.cy, True)
      
        # Step 2: 3D Gaussian covariance
        cov3ds, dcov3d_drots, dcov3d_dscales = gsc.computeCov3D(
            rots, scales, depths, True)
      
        # Step 3: 2D Gaussian covariance
        cov2ds, dcov2d_dcov3ds, dcov2d_dpcs = gsc.computeCov2D(
            cov3ds, pcs, cam.Rcw, depths, cam.fx, cam.fy, cam.width, cam.height, True)
      
        # Step 4: Apply offsets to palette colors in LAB space
        # palette_lab: (num_palette, 3) = [L, A, B]
        # delta_L, delta_A, delta_B: (N, num_palette)
      
        # Expand palette for all Gaussians: (num_palette, 3) → (N, num_palette, 3)
        palette_expanded = palette_lab.unsqueeze(0).expand(pws.shape[0], -1, -1)
      
        # Apply offsets in LAB space
        palette_L = palette_expanded[..., 0] + delta_L  # (N, num_palette)
        palette_A = palette_expanded[..., 1] + delta_A  # (N, num_palette)
        palette_B = palette_expanded[..., 2] + delta_B  # (N, num_palette)
      
        palette_modified = torch.stack([palette_L, palette_A, palette_B], dim=-1)  # (N, num_palette, 3)
      
        # Step 5: Compute alpha blending weights (SEQUENTIAL - paper's approach)
        # w[0] = alpha[0]
        # w[i] = alpha[i] * prod(1 - alpha[j] for j < i)
        weights = torch.zeros_like(alphas_palette)  # (N, num_palette)
        weights[:, 0] = alphas_palette[:, 0]
        cumulative_transmittance = 1.0 - alphas_palette[:, 0]
        for i in range(1, num_palette):
            weights[:, i] = alphas_palette[:, i] * cumulative_transmittance
            cumulative_transmittance = cumulative_transmittance * (1.0 - alphas_palette[:, i])
          
        # Step 6: Blend palette colors in LAB space
        # colors_lab = sum_i weights[i] * palette_modified[i]
        colors_lab = torch.einsum('np,npc->nc', weights, palette_modified)  # (N, 3)
      
        # Step 7: Splat to image (LAB image)
        cinv2ds, areas, dcinv2d_dcov2ds = gsc.inverseCov2D(cov2ds, depths, True)
      
        # Splat full image (with offsets)
        image, contrib, final_tau, patch_range_per_tile, gsid_per_patch = \
            gsc.splat(cam.height, cam.width, 3, us, cinv2ds, alphas_gaussian, depths, colors_lab, areas)
      
        # Splat diffuse-only image (without offsets, just base palette)
        colors_base_lab = torch.einsum('np,npc->nc', weights, palette_expanded)  # (N, 3)
        image_diff, contrib_diff, final_tau_diff, patch_range_per_tile_diff, gsid_per_patch_diff = \
            gsc.splat(cam.height, cam.width, 3, us, cinv2ds, alphas_gaussian, depths, colors_base_lab, areas)
      
        # Store for backward
        ctx.cam = cam
        ctx.num_palette = num_palette
      
        ctx.save_for_backward(
            us, cinv2ds, alphas_gaussian, 
            palette_lab, palette_expanded, palette_modified, 
            alphas_palette, weights,
            depths, colors_lab, colors_base_lab,
            contrib, final_tau, patch_range_per_tile, gsid_per_patch,
            contrib_diff, final_tau_diff, patch_range_per_tile_diff, gsid_per_patch_diff,
            dcinv2d_dcov2ds, dcov2d_dcov3ds,
            dcov3d_drots, dcov3d_dscales,
            du_dpcs, dcov2d_dpcs
        )
      
        return image, image_diff, weights, depths > 0.2
  
    @staticmethod
    def backward(ctx, dloss_dimage, dloss_dimage_diff, dloss_dweights_external, _unused):
        cam = ctx.cam
        num_palette = ctx.num_palette
      
        us, cinv2ds, alphas_gaussian, \
            palette_lab, palette_expanded, palette_modified, \
            alphas_palette, weights, \
            depths, colors_lab, colors_base_lab, \
            contrib, final_tau, patch_range_per_tile, gsid_per_patch, \
            contrib_diff, final_tau_diff, patch_range_per_tile_diff, gsid_per_patch_diff, \
            dcinv2d_dcov2ds, dcov2d_dcov3ds, \
            dcov3d_drots, dcov3d_dscales, \
            du_dpcs, dcov2d_dpcs = ctx.saved_tensors
      
        # Backward through main image splatting
        dloss_dus_1, dloss_dcinv2ds_1, dloss_dalphas_gaussian_1, dloss_dcolors_lab = \
            gsc.splatB(cam.height, cam.width, 3, us, cinv2ds, alphas_gaussian,
                       depths, colors_lab, contrib, final_tau,
                       patch_range_per_tile, gsid_per_patch, dloss_dimage)
      
        # Backward through diffuse image splatting
        dloss_dus_2, dloss_dcinv2ds_2, dloss_dalphas_gaussian_2, dloss_dcolors_base_lab = \
            gsc.splatB(cam.height, cam.width, 3, us, cinv2ds, alphas_gaussian,
                       depths, colors_base_lab, contrib_diff, final_tau_diff,
                       patch_range_per_tile_diff, gsid_per_patch_diff, dloss_dimage_diff)
      
        # Combine gradients from both images
        dloss_dus = dloss_dus_1 + dloss_dus_2
        dloss_dcinv2ds = dloss_dcinv2ds_1 + dloss_dcinv2ds_2
        dloss_dalphas_gaussian = dloss_dalphas_gaussian_1 + dloss_dalphas_gaussian_2
      
        dloss_dcolors_lab = dloss_dcolors_lab.squeeze(1)  # (N, 3)
        dloss_dcolors_base_lab = dloss_dcolors_base_lab.squeeze(1)  # (N, 3)
      
        # Gradient w.r.t. palette_modified (from main image)
        dloss_dpalette_modified = torch.einsum('nc,np->npc', dloss_dcolors_lab, weights)
      
        # Gradient w.r.t. palette_expanded (from diffuse image)
        dloss_dpalette_expanded = torch.einsum('nc,np->npc', dloss_dcolors_base_lab, weights)
      
        # Gradient w.r.t. weights (from both images)
        dloss_dweights_from_main = torch.einsum('nc,npc->np', dloss_dcolors_lab, palette_modified)
        dloss_dweights_from_diff = torch.einsum('nc,npc->np', dloss_dcolors_base_lab, palette_expanded)
        dloss_dweights_total = dloss_dweights_from_main + dloss_dweights_from_diff + dloss_dweights_external
      
        # Gradient w.r.t. offsets (only from main image through palette_modified)
        dloss_ddelta_L = dloss_dpalette_modified[..., 0]  # (N, num_palette)
        dloss_ddelta_A = dloss_dpalette_modified[..., 1]  # (N, num_palette)
        dloss_ddelta_B = dloss_dpalette_modified[..., 2]  # (N, num_palette)
      
        # Gradient w.r.t. base palette (from both images)
        dloss_dpalette_lab = (dloss_dpalette_modified + dloss_dpalette_expanded).sum(dim=0)  # (num_palette, 3)
      
        # Gradient w.r.t. alphas_palette (through sequential alpha blending)
        dloss_dalphas_palette = torch.zeros_like(alphas_palette)
      
        # For first color: w[0] = alpha[0]
        dloss_dalphas_palette[:, 0] = dloss_dweights_total[:, 0]
      
        # For remaining colors, need to compute derivative of recursive formula
        for i in range(1, num_palette):
            # Direct term: d w[i] / d alpha[i] = prod_{j<i}(1 - alpha[j])
            cumul_prod = torch.ones(alphas_palette.shape[0], device=alphas_palette.device)
            for j in range(i):
                cumul_prod = cumul_prod * (1.0 - alphas_palette[:, j])
            dloss_dalphas_palette[:, i] += dloss_dweights_total[:, i] * cumul_prod
          
            # Chain rule through earlier alphas affecting this weight
            for j in range(i):
                prod_without_j = torch.ones(alphas_palette.shape[0], device=alphas_palette.device)
                for k in range(i):
                    if k != j:
                        prod_without_j = prod_without_j * (1.0 - alphas_palette[:, k])
                dloss_dalphas_palette[:, j] += -dloss_dweights_total[:, i] * alphas_palette[:, i] * prod_without_j
              
        # Geometric gradients (standard 3DGS)
        dpc_dpws = cam.Rcw
        dloss_dcov2ds = dloss_dcinv2ds @ dcinv2d_dcov2ds
        dloss_drots = dloss_dcov2ds @ dcov2d_dcov3ds @ dcov3d_drots
        dloss_dscales = dloss_dcov2ds @ dcov2d_dcov3ds @ dcov3d_dscales
        dloss_dpws = dloss_dus @ du_dpcs @ dpc_dpws + dloss_dcov2ds @ dcov2d_dpcs @ dpc_dpws
      
        return dloss_dpws.squeeze(), \
            dloss_dpalette_lab, \
            dloss_dalphas_palette, \
            dloss_ddelta_A, \
            dloss_ddelta_B, \
            dloss_ddelta_L, \
            dloss_dalphas_gaussian.squeeze().unsqueeze(1), \
            dloss_dscales.squeeze(), \
            dloss_drots.squeeze(), \
            dloss_dus.squeeze(), \
            None, \
            None

def get_training_params(gs_set, L, num_palette=5, num_bases=8, save=True, merge_threshold=3.0):
    """Initialize training parameters for RecolorGaussian"""
    
    gs = gs_set.gs
    pws = torch.from_numpy(gs['pw']).type(torch.float32).to('cuda').requires_grad_()
    rots_raw = torch.from_numpy(gs['rot']).type(torch.float32).to('cuda').requires_grad_()
    scales_raw = get_scales_raw(torch.from_numpy(gs['scale']).type(torch.float32).to('cuda')).requires_grad_()
    alphas_raw = get_alphas_raw(torch.from_numpy(gs['alpha'][:, np.newaxis]).type(torch.float32).to('cuda')).requires_grad_()
    
    # Extract initial palette in RGB space from 3 anchor views
    print(f"Using 3 anchor views for palette extraction...")
    
    view_dirs = get_view_directions(gs_set)
    anchor_views = select_3_anchor_views(view_dirs)
    print(f"Selected anchor views: {anchor_views}")
    
    anchor_images_rgb = []
    
    for idx in anchor_views:
      img_lab = gs_set.images[idx]  # (3, H, W) in normalized LAB [0,1]
      
      # Denormalize LAB - handle (3, H, W) format
      L = img_lab[0] * 100.0
      A = img_lab[1] * 255.0 - 128.0
      B = img_lab[2] * 255.0 - 128.0
      img_lab_unnorm = torch.stack([L, A, B], dim=0)  # (3, H, W) in standard LAB
      
      # Convert to RGB ON CPU (move to CPU first!)
      img_lab_np = img_lab_unnorm.cpu().numpy().transpose(1, 2, 0)  # (H, W, 3) - now on CPU
      img_rgb_np = lab2rgb(img_lab_np)  # (H, W, 3) in [0, 1] - stays on CPU
      anchor_images_rgb.append(img_rgb_np)  # Keep as numpy array on CPU!
      
    if save:
      # Save anchor images
      for i, img_rgb_np in enumerate(anchor_images_rgb):
        img_to_save = torch.from_numpy(img_rgb_np).permute(2, 0, 1)  # Convert for saving
        save_image(img_to_save.clamp(0, 1), f"anchor_image_{i}.png")
      print(f'Anchor images saved.')
      
    # Flatten and compute palette in RGB (ALL ON CPU NOW!)
    print("Computing convex hull from pixel colors...")
    from scipy.spatial import ConvexHull
    
    # Flatten all numpy arrays (already on CPU)
    all_pixels = []
    for img_rgb_np in anchor_images_rgb:
      pixels = img_rgb_np.reshape(-1, 3)  # (H*W, 3)
      all_pixels.append(pixels)
      
    rgb_np = np.concatenate(all_pixels, axis=0)  # (total_pixels, 3)
    print(f"Total pixels from anchor views: {rgb_np.shape[0]}")
    
    # ConvexHull computation (pure CPU)
    og_hull = ConvexHull(rgb_np)
    hvertices, hfaces = get_faces_vertices(og_hull)
    palette_rgb_np = simplified_convex_hull(num_palette, hvertices, hfaces).vs
    palette_rgb = torch.from_numpy(palette_rgb_np).type(torch.float32).to('cuda')
    
    print('Initial Palette (RGB) before merging:\n', palette_rgb.cpu().numpy() * 255.)
    
    # Convert RGB palette to LAB for merging
    palette_rgb_np = palette_rgb.cpu().numpy()
    palette_lab_np = rgb2lab(palette_rgb_np.reshape(-1, 1, 3)).reshape(-1, 3)  # Standard LAB range
    
    print('Palette LAB values before merging:')
    for i, color in enumerate(palette_lab_np):
      L, A, B = color
      chroma = np.sqrt(A**2 + B**2)
      print(f'  Color {i}: L={L:.2f}, A={A:.2f}, B={B:.2f}, chroma={chroma:.2f}')
      
    # Merge similar colors in AB subspace (Equation 4 in paper)
    # D(p1, p2) = sqrt((A1-A2)^2 + (B1-B2)^2)
    merged_palette_lab = []
    used = [False] * len(palette_lab_np)
    
    for i in range(len(palette_lab_np)):
      if used[i]:
        continue
      
      L_sum, A_sum, B_sum = palette_lab_np[i]
      count = 1
      used[i] = True
      
      print(f'\nProcessing color {i}: L={palette_lab_np[i][0]:.2f}, A={palette_lab_np[i][1]:.2f}, B={palette_lab_np[i][2]:.2f}')
      
      for j in range(i + 1, len(palette_lab_np)):
        if used[j]:
          continue
        
        A_diff = palette_lab_np[i][1] - palette_lab_np[j][1]
        B_diff = palette_lab_np[i][2] - palette_lab_np[j][2]
        ab_distance = np.sqrt(A_diff**2 + B_diff**2)
        
        print(f'  Comparing with color {j}: L={palette_lab_np[j][0]:.2f}, A={palette_lab_np[j][1]:.2f}, B={palette_lab_np[j][2]:.2f}')
        print(f'    AB distance: {ab_distance:.4f}, threshold: {merge_threshold}')
        
        if ab_distance < merge_threshold:
          print(f'    → MERGING!')
          L_sum += palette_lab_np[j][0]
          A_sum += palette_lab_np[j][1]
          B_sum += palette_lab_np[j][2]
          count += 1
          used[j] = True
          
      merged_palette_lab.append([L_sum / count, A_sum / count, B_sum / count])
      print(f'  Final color: L={L_sum/count:.2f}, A={A_sum/count:.2f}, B={B_sum/count:.2f}, merged {count} colors')
    
    palette_lab_np = np.array(merged_palette_lab)
    print(f'Palette size after merging (threshold={merge_threshold}): {len(palette_lab_np)}')

    # Normalize to [0, 1]
    palette_lab_normalized = normalize_lab(palette_lab_np)
    palette_lab_tensor = torch.from_numpy(palette_lab_normalized).float().to('cuda')
    
    print('Final Palette (LAB normalized):\n', palette_lab_normalized)
    
    # Initialize palette_raw using INVERSE SIGMOID (logit)
    palette_clamped = torch.clamp(palette_lab_tensor, min=1e-7, max=1.0-1e-7)
    palette_raw = torch.logit(palette_clamped).requires_grad_()
    
    # Save palette visualization (convert back to RGB)
    palette_rgb_merged = lab2rgb(palette_lab_np.reshape(-1, 1, 3)).reshape(-1, 3)
    print('Final Palette (RGB):\n', palette_rgb_merged * 255.)
    
    palette_img = np.clip(0, 255, palette2swatch(palette_rgb_merged) * 255.).astype(np.uint8)
    save_image_to_file(palette_img, 'palettes/init_palette.png', clobber=True)
    
    # Alpha blending opacities (initialize to encourage sparsity)
    actual_palette_size = len(palette_lab_normalized)
    alphas_palette_raw = torch.randn(gs['pw'].shape[0], actual_palette_size, device='cuda') * 0.1
    alphas_palette_raw = alphas_palette_raw.requires_grad_()
    
    # Offset parameters (start at zero)
    delta_A_raw = torch.zeros(gs['pw'].shape[0], actual_palette_size, device='cuda').requires_grad_()
    delta_B_raw = torch.zeros(gs['pw'].shape[0], actual_palette_size, device='cuda').requires_grad_()
    
    # Neural basis coefficients (f in paper)
    f_raw = torch.randn(gs['pw'].shape[0], num_bases, device='cuda') * 0.01
    f_raw = f_raw.requires_grad_()
    
    params = {
      "pws": pws,
      "palette_raw": palette_raw,
      "alphas_palette_raw": alphas_palette_raw,
      "delta_A_raw": delta_A_raw,
      "delta_B_raw": delta_B_raw,
      "f_raw": f_raw,
      "alphas_raw": alphas_raw,
      "scales_raw": scales_raw,
      "rots_raw": rots_raw
    }
    
    adam_params = [
      {"params": [pws], "lr": 0.00016, "name": "pws"},
      {"params": [palette_raw], "lr": 0.0, "name": "palette_raw"},
      {"params": [alphas_palette_raw], "lr": 0.008, "name": "alphas_palette_raw"},
      {"params": [delta_A_raw], "lr": 0.005, "name": "delta_A_raw"},
      {"params": [delta_B_raw], "lr": 0.005, "name": "delta_B_raw"},
      {"params": [f_raw], "lr": 0.0, "name": "f_raw"},
      {"params": [alphas_raw], "lr": 0.025, "name": "alphas_raw"},
      {"params": [scales_raw], "lr": 0.005, "name": "scales_raw"},
      {"params": [rots_raw], "lr": 0.001, "name": "rots_raw"},
    ]
    
    return params, adam_params, actual_palette_size

def update_params(optimizer, params, new_params):
    for group in optimizer.param_groups:
        if group['name'] not in ('palette_raw', 'mlp'):
            param_new = new_params[group["name"]]
            state = optimizer.state.get(group['params'][0], None)
            if state is not None:
                state["exp_avg"] = torch.cat((state["exp_avg"], torch.zeros_like(param_new)), dim=0)
                state["exp_avg_sq"] = torch.cat((state["exp_avg_sq"], torch.zeros_like(param_new)), dim=0)
                del optimizer.state[group['params'][0]]
                group["params"][0] = torch.nn.Parameter(
                    torch.cat((group["params"][0], param_new), dim=0).requires_grad_(True))
                optimizer.state[group['params'][0]] = state
                params[group["name"]] = group["params"][0]
            else:
                group["params"][0] = torch.nn.Parameter(
                    torch.cat((group["params"][0], param_new), dim=0).requires_grad_(True))
                params[group["name"]] = group["params"][0]


def prune_params(optimizer, params, mask):
    for group in optimizer.param_groups:
        if group['name'] not in ('palette_raw', 'mlp'):
            state = optimizer.state.get(group['params'][0], None)
            if state is not None:
                state["exp_avg"] = state["exp_avg"][mask]
                state["exp_avg_sq"] = state["exp_avg_sq"][mask]
                del optimizer.state[group['params'][0]]
                group["params"][0] = torch.nn.Parameter(
                    (group["params"][0][mask].requires_grad_(True)))
                optimizer.state[group['params'][0]] = state
                params[group["name"]] = group["params"][0]
            else:
                group["params"][0] = torch.nn.Parameter(
                    group["params"][0][mask].requires_grad_(True))
                params[group["name"]] = group["params"][0]


class GSModel(torch.nn.Module):
    def __init__(self, sense_size, max_steps, sh_order=3, num_palette=5, num_bases=8):
        super().__init__()
        self.cunt = None
        self.grad_accum = None
        self.cam = None
        self.num_palette = num_palette
        self.num_bases = num_bases
        
        # offsets scale
        #self.L_offsets_scale = L_offsets_scale
        #self.AB_offsets_scale = AB_offsets_scale
        
        # Neural basis MLP
        self.neural_basis_mlp = NeuralBasisMLP(num_bases=num_bases, num_palette=num_palette).to('cuda')
        
        # Paper's densification settings
        self.grad_threshold = 3e-8
        self.scale_threshold = 0.01 * sense_size
        self.alpha_threshold = 0.001
        self.big_threshold = 0.1 * sense_size
        self.reset_alpha_val = 0.01
        
        self.iteration = 0
        self.pws_lr_scheduler = get_expon_lr_func(lr_init=1e-4 * sense_size,
                                                  lr_final=1e-6 * sense_size,
                                                  lr_delay_mult=0.01,
                                                  max_steps=max_steps)
        
        # Paper's training schedule
        self.fix_palette_until_iter = 1000  # Fix palette for first 1000 iterations
        self.introduce_offsets_at_iter = 7000  # Introduce offsets after 7000 iterations
        
        # Tau schedule for sparsity loss
        self.tau_schedule = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]

    def get_current_tau(self):
        """Get current tau value based on iteration"""
        tau_idx = min(self.iteration // 1000, len(self.tau_schedule) - 1)
        return self.tau_schedule[tau_idx]

    def forward(
            self,
            pws,
            palette_raw,
            alphas_palette_raw,
            delta_A_raw,
            delta_B_raw,
            f_raw,
            alphas_raw,
            scales_raw,
            rots_raw,
            cam):
        
        self.cam = cam
        self.us = torch.zeros([pws.shape[0], 2], dtype=torch.float32,
                              device='cuda', requires_grad=True)
        
        # Activations
        alphas_gaussian = get_alphas(alphas_raw)
        scales = get_scales(scales_raw)
        rots = get_rots(rots_raw)
        palette_lab = torch.sigmoid(palette_raw)  # Keep in [0, 1] (normalized LAB)
        alphas_palette = torch.sigmoid(alphas_palette_raw)  # (N, num_palette) in [0, 1]
        
        # Offsets (only use after warmup)
        if self.iteration < self.introduce_offsets_at_iter:
            #delta_A = torch.zeros_like(delta_A_raw)
            #delta_B = torch.zeros_like(delta_B_raw)
            delta_A = delta_A_raw
            delta_B = delta_B_raw
            #delta_A = torch.tanh(delta_A_raw) * self.AB_offsets_scale
            #delta_B = torch.tanh(delta_B_raw) * self.AB_offsets_scale
            delta_L = torch.zeros(pws.shape[0], self.num_palette, device='cuda')
        else:
            # NO tanh! Direct optimization with regularization
            delta_A = delta_A_raw
            delta_B = delta_B_raw
            #delta_A = torch.tanh(delta_A_raw) * self.AB_offsets_scale
            #delta_B = torch.tanh(delta_B_raw) * self.AB_offsets_scale
            
            # Compute view-dependent delta_L using neural bases
            view_dirs = pws - cam.twc  # (N, 3)
            view_dirs = view_dirs / (torch.norm(view_dirs, dim=1, keepdim=True) + 1e-8)
            
            neural_bases = self.neural_basis_mlp(view_dirs)  # (N, num_bases, num_palette)
            # delta_L = sum_j f[j] * NB[j], where f: (N, num_bases), NB: (N, num_bases, num_palette)
            delta_L = torch.einsum('nb,nbp->np', f_raw, neural_bases)  # (N, num_palette)
            #delta_L = torch.tanh(delta_L) * 0.1
        
        # Forward pass
        image, image_diff, weights, self.mask = GSFunction.apply(
            pws, palette_lab, alphas_palette, delta_A, delta_B, delta_L,
            alphas_gaussian, scales, rots, self.us, cam, self.num_palette
        )
        
        return image, image_diff, palette_lab, weights, delta_L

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
        # Prune
        selected_by_small_alpha = params["alphas_raw"].squeeze() < get_alphas_raw(self.alpha_threshold)
        selected_by_big_scale = torch.max(params["scales_raw"], axis=1)[0] > get_scales_raw(self.big_threshold)
        selected_for_prune = torch.logical_or(selected_by_small_alpha, selected_by_big_scale)
        selected_for_remain = torch.logical_not(selected_for_prune)
        prune_params(optimizer, params, selected_for_remain)

        grads = self.grad_accum.squeeze()[selected_for_remain] / self.cunt[selected_for_remain]
        grads[grads.isnan()] = 0.0
        
        pws = params["pws"]
        palette_raw = params["palette_raw"]
        alphas_palette_raw = params["alphas_palette_raw"]
        delta_A_raw = params["delta_A_raw"]
        delta_B_raw = params["delta_B_raw"]
        f_raw = params["f_raw"]
        alphas = get_alphas(params["alphas_raw"])
        scales = get_scales(params["scales_raw"])
        rots = get_rots(params["rots_raw"])
        
        selected_by_grad = grads >= self.grad_threshold
        selected_by_scale = torch.max(scales, axis=1)[0] <= self.scale_threshold

        selected_for_clone = torch.logical_and(selected_by_grad, selected_by_scale)
        selected_for_split = torch.logical_and(selected_by_grad, torch.logical_not(selected_by_scale))

        # Clone
        pws_cloned = pws[selected_for_clone]
        alphas_palette_raw_cloned = alphas_palette_raw[selected_for_clone]
        delta_A_raw_cloned = delta_A_raw[selected_for_clone]
        delta_B_raw_cloned = delta_B_raw[selected_for_clone]
        f_raw_cloned = f_raw[selected_for_clone]
        alphas_cloned = alphas[selected_for_clone]
        scales_cloned = scales[selected_for_clone]
        rots_cloned = rots[selected_for_clone]

        # Split
        rots_splited = rots[selected_for_split]
        means = torch.zeros((rots_splited.size(0), 3), device="cuda")
        stds = scales[selected_for_split]
        samples = torch.normal(mean=means, std=stds)
        pws_splited = pws[selected_for_split] + rotate_vector_by_quaternion(rots_splited, samples)
        alphas_splited = alphas[selected_for_split]
        scales[selected_for_split] = scales[selected_for_split] / 1.6
        scales_splited = scales[selected_for_split]
        alphas_palette_raw_splited = alphas_palette_raw[selected_for_split]
        delta_A_raw_splited = delta_A_raw[selected_for_split]
        delta_B_raw_splited = delta_B_raw[selected_for_split]
        f_raw_splited = f_raw[selected_for_split]

        new_params = {
            "pws": torch.cat([pws_cloned, pws_splited]),
            "palette_raw": palette_raw,
            "alphas_palette_raw": torch.cat([alphas_palette_raw_cloned, alphas_palette_raw_splited]),
            "delta_A_raw": torch.cat([delta_A_raw_cloned, delta_A_raw_splited]),
            "delta_B_raw": torch.cat([delta_B_raw_cloned, delta_B_raw_splited]),
            "f_raw": torch.cat([f_raw_cloned, f_raw_splited]),
            "alphas_raw": get_alphas_raw(torch.cat([alphas_cloned, alphas_splited])),
            "scales_raw": get_scales_raw(torch.cat([scales_cloned, scales_splited])),
            "rots_raw": torch.cat([rots_cloned, rots_splited])
        }

        update_params(optimizer, params, new_params)
        print("---------------------")
        print("gaussian density update report")
        print("pruned num: ", int(torch.sum(selected_for_prune)))
        print("cloned num: ", int(torch.sum(selected_for_clone)))
        print("splited num: ", int(torch.sum(selected_for_split)))
        print("total gaussian number: ", params['pws'].shape[0])
        print("---------------------")
        self.grad_accum = None
        self.cunt = None

    def reset_alpha(self, params, optimizer):
        reset_alpha_raw_val = get_alphas_raw(self.reset_alpha_val)
        rest_mask = params['alphas_raw'] > reset_alpha_raw_val
        params['alphas_raw'][rest_mask] = torch.ones_like(
            params['alphas_raw'])[rest_mask] * reset_alpha_raw_val
        alpha_param = list(
            filter(lambda x: x["name"] == "alphas_raw", optimizer.param_groups))[0]
        state = optimizer.state.get(alpha_param['params'][0], None)
        state["exp_avg"] = torch.zeros_like(params['alphas_raw'])
        state["exp_avg_sq"] = torch.zeros_like(params['alphas_raw'])
        del optimizer.state[alpha_param['params'][0]]
        optimizer.state[alpha_param['params'][0]] = state

    def update_pws_lr(self, optimizer):
        """Update learning rates based on iteration"""
        # Update position learning rate
        pws_lr = self.pws_lr_scheduler(self.iteration)
        pws_param = list(filter(lambda x: x["name"] == "pws", optimizer.param_groups))[0]
        pws_param['lr'] = pws_lr
        
        # Update palette learning rate (fix for first 1000 iterations)
        palette_param = list(filter(lambda x: x["name"] == "palette_raw", optimizer.param_groups))[0]
        if self.iteration < self.fix_palette_until_iter:
          palette_param['lr'] = 0.0  # Fixed
        else:
          palette_param['lr'] = 0.008  # Normal learning rate
          
        # Update neural offset learning rates (introduce after 7000 iterations)
        # ΔA and ΔB are NOT neural offsets, they're always active
        # Only f_raw (neural basis coefficients) and MLP are introduced at 7000
        f_param = list(filter(lambda x: x["name"] == "f_raw", optimizer.param_groups))[0]
        mlp_param = list(filter(lambda x: x["name"] == "mlp", optimizer.param_groups))[0]
        
        if self.iteration < self.introduce_offsets_at_iter:
          f_param['lr'] = 0.0  # Not yet introduced
          mlp_param['lr'] = 0.0  # Not yet introduced
        else:
          f_param['lr'] = 0.005  # Normal learning rate
          mlp_param['lr'] = 0.001  # Normal learning rate (paper uses 0.001 for MLP)
          
        self.iteration += 1