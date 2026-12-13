import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from PIL import Image
import time
import matplotlib.pyplot as plt

import os
import sys
import json

from gsplat.gau_io import *
from gsplat.gsmodel_pg import GSFunction
from gsplat.simplepalettes import *
from gsplat.utils import get_palette, get_alphas, get_scales, get_rots
import gsplatcu as gsc

# Camera class to match training
class Camera:
    def __init__(self, Rcw, tcw, fx, fy, cx, cy, width, height):
        self.Rcw = Rcw
        self.tcw = tcw
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.twc = torch.linalg.inv(Rcw) @ (-tcw)

def rgb_to_lab(rgb):
    """Convert RGB [0,1] to Lab"""
    rgb = rgb * 255.0
    lab = torch.zeros_like(rgb)
    lab[0] = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    lab[1] = (rgb[0] - rgb[1]) * 0.5
    lab[2] = (rgb[1] - rgb[2]) * 0.5
    return lab

def l21_sparsity_loss(palette, palette_init, epsilon=1e-8, frozen_mask=None):
    """
    L2,1 sparsity regularization on palette changes
    
    Args:
        palette: Current palette (num_colors, 3)
        palette_init: Initial palette (num_colors, 3)
        epsilon: Small constant for numerical stability
        frozen_mask: Boolean mask (num_colors,) where True = frozen color
    """
    delp = palette - palette_init
    
    # Apply mask: set frozen colors' deltas to zero
    if frozen_mask is not None:
        delp = delp * (~frozen_mask).unsqueeze(1).float()
    
    l2_per_color = torch.norm(delp, p=2, dim=1)
    l21_norm = torch.sum(torch.sqrt(l2_per_color ** 2 + epsilon))
    return l21_norm

def splat_weights(pws, weights, alphas, scales, rots, us, cinv2ds, areas, depths, 
          height, width, palette_shape):
    """
    Splat palette weights to get per-pixel weight distribution.
    Weights are already normalized per Gaussian.
    """
    # Splat weights directly - no processing needed
    layer = gsc.splat(height, width, int(palette_shape), us, cinv2ds, alphas, depths, weights, areas)[0]
    layer = layer.permute(1, 2, 0).cpu()  # (H, W, num_palette)
    
    return layer

def print_pixel_weights(weights_map, pixel_x, pixel_y, palette_raw, label=""):
    """Print detailed weight analysis for a specific pixel"""
    pixel_weights = weights_map[pixel_y, pixel_x]
    
    # Get TRUE palette colors (after sigmoid)
    if label != "\nInitial ": # not initial state meaning that it's taking raw version of palette
      palette_true = torch.sigmoid(palette_raw) * 255.
    else:
      palette_true = palette_raw * 255.
    
    print(f"{label}Pixel ({pixel_x}, {pixel_y}) weights:")
    print(f"  Sum: {pixel_weights.sum():.6f}")
    
    # Print in original order (no sorting)
    for idx in range(len(pixel_weights)):
      weight = pixel_weights[idx].item()
      if weight > 0.001:  # Only show significant weights
        color = palette_true[idx]
        print(f"    Color {idx}: {weight:.4f} - RGB[{color[0]:.0f}, {color[1]:.0f}, {color[2]:.0f}]")
      
    # Sparsity measure: count non-zero weights
    num_active = (pixel_weights > 0.01).sum().item()
    print(f"  Active colors (>1%): {num_active}/{len(pixel_weights)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gs", help="the input 3d gaussians path")
    parser.add_argument("--cam", help="the input camera json path")
    parser.add_argument("--dir", help="the output image path")
    parser.add_argument("--range", help="the range of views for rendering")
    parser.add_argument("--view", type=int, default=0, help="which view to edit")
    parser.add_argument("--edit_x", type=int, default=318, help="pixel x coordinate")
    parser.add_argument("--edit_y", type=int, default=87, help="pixel y coordinate")
    parser.add_argument("--target_r", type=int, default=233, help="target R value (0-255)")
    parser.add_argument("--target_g", type=int, default=168, help="target G value (0-255)")
    parser.add_argument("--target_b", type=int, default=169, help="target B value (0-255)")
    parser.add_argument("--lr_shs", type=float, default=0.01, help="learning rate for SH")
    parser.add_argument("--lr_palette", type=float, default=0.1, help="learning rate for palette")
    parser.add_argument("--max_iters", type=int, default=100, help="maximum optimization iterations")
    parser.add_argument("--jnd_threshold", type=float, default=2.3, help="JND threshold for early stopping")
    parser.add_argument("--palette_reg", type=float, default=0.1, help="palette L2,1 regularization weight")
    parser.add_argument("--use_shs", action='store_true', help="Use shs to do optimization")
    parser.add_argument("--shs_reg", type=float, default=0.0, help="SH regularization weight")
    parser.add_argument("--resize", type=float, default=1.0, 
                       help="resize factor for image resolution (e.g., 0.5 for half resolution)")
    parser.add_argument("--focal-scale", type=float, default=None,
                       help="separate scale factor for focal length (if None, uses --resize value)")
    parser.add_argument("--freeze_palette", type=int, nargs='*', default=None,
                       help="indices of palette colors to freeze (0-indexed). Use empty list [] to freeze none. Default: None (freeze [2, 4] for white/black)")
    args = parser.parse_args()
    
    # Use resize value for focal scale if not separately specified
    focal_scale = args.focal_scale if args.focal_scale is not None else args.resize
    
    print(f"Resolution scale: {args.resize}")
    print(f"Focal length scale: {focal_scale}")
    
    # Create output directory
    if not os.path.exists(args.dir):
        os.makedirs(args.dir)
    
    # Load trained model
    print(f"Loading model from {args.gs}...")
    gs = np.load(args.gs)
    
    # Load camera info
    with open(args.cam, "r") as file:
        cameras = json.load(file)
    
    # Load parameters
    pws = torch.from_numpy(gs['pws']).type(torch.float32).to('cuda').requires_grad_(False)
    rots = torch.from_numpy(gs['rots']).type(torch.float32).to('cuda').requires_grad_(False)
    scales = torch.from_numpy(gs['scales']).type(torch.float32).to('cuda').requires_grad_(False)
    alphas = torch.from_numpy(gs['alphas']).type(torch.float32).to('cuda').requires_grad_(False)
    weights = torch.from_numpy(gs['weights']).type(torch.float32).to('cuda').requires_grad_(False)
    shs = torch.from_numpy(gs['shs']).type(torch.float32).to('cuda').requires_grad_(True)
    palette = torch.from_numpy(gs['palette']).type(torch.float32).to('cuda')
    
    print('Initial palette (post-sigmoid [0,1]):\n', palette * 255.)
    
    # Create frozen palette mask
    num_palette = palette.shape[0]
    frozen_mask = torch.zeros(num_palette, dtype=torch.bool, device='cuda')
    
    # Handle freeze_palette argument
    if args.freeze_palette is None:
        # Default behavior: freeze indices 2 and 4 (white and black)
        freeze_indices = [2, 4]
        frozen_mask[freeze_indices] = True
        print(f"\nFrozen palette colors (default): {freeze_indices}")
    elif len(args.freeze_palette) == 0:
        # Empty list provided: freeze nothing
        freeze_indices = []
        print(f"\nNo palette colors frozen (all palette colors will be optimized)")
    else:
        # Custom indices provided
        freeze_indices = args.freeze_palette
        frozen_mask[freeze_indices] = True
        print(f"\nFrozen palette colors (custom): {freeze_indices}")
    
    # Print frozen colors
    for idx in freeze_indices:
        if idx < num_palette:
            print(f"  Color {idx}: RGB[{palette[idx, 0]*255:.0f}, {palette[idx, 1]*255:.0f}, {palette[idx, 2]*255:.0f}] - FROZEN")
    
    # Get camera for the view to edit
    c = cameras[args.view]
    
    # Read camera parameters from JSON and apply scaling
    width = int(c['width'] * args.resize)
    height = int(c['height'] * args.resize)
    fx = c['fx'] * focal_scale
    fy = c['fy'] * focal_scale
    cx = width / 2.0
    cy = height / 2.0
    
    # Scale pixel coordinates
    edit_x = int(args.edit_x)
    edit_y = int(args.edit_y)
    
    # Target color
    target = torch.tensor([args.target_r, args.target_g, args.target_b], device='cuda', dtype=torch.float32) / 255.
    
    print(f"\nEditing configuration:")
    print(f"  View: {args.view}")
    print(f"  Image Size: {width} x {height} (original: {c['width']} x {c['height']})")
    print(f"  fx: {fx:.4f} (original: {c['fx']:.4f}), fy: {fy:.4f} (original: {c['fy']:.4f})")
    print(f"  cx: {cx:.4f}, cy: {cy:.4f}")
    print(f"  Resolution scale: {args.resize}")
    print(f"  Focal scale: {focal_scale}")
    print(f"  Pixel (original): ({args.edit_x}, {args.edit_y})")
    print(f"  Pixel (scaled): ({edit_x}, {edit_y})")
    print(f"  Target RGB: {target * 255.}")
    print(f"  JND threshold: {args.jnd_threshold}")
    print(f"  Palette optimization: logit space with sigmoid activation (auto-constrains to [0,1])")
    
    # Load camera extrinsics
    tcw = torch.from_numpy(np.array(c['tcw'])).type(torch.float32).to('cuda')
    Rcw = torch.from_numpy(np.array(c['rotation']).T).type(torch.float32).to('cuda')
    cam = Camera(Rcw, tcw, fx, fy, cx, cy, width, height)
    
    # Initialize palette_raw using INVERSE SIGMOID (logit)
    palette_clamped = torch.clamp(palette, min=1e-7, max=1.0-1e-7)
    palette_raw = torch.logit(palette_clamped).requires_grad_(True)
    
    # Store initial palette_raw for frozen colors
    palette_raw_init = palette_raw.clone().detach()
    
    # Save initial palette
    palette_init_np = palette.cpu().numpy()
    palette_init_img = np.clip(palette2swatch(palette_init_np) * 255., 0, 255).astype(np.uint8)
    save_image_to_file(palette_init_img, os.path.join(args.dir, 'palette_initial.png'), clobber=True)
    print(f"Saved initial palette to {args.dir}/palette_initial.png")
    
    # Setup optimizer
    if args.use_shs:
      optimizer = optim.Adam([
          {"params": [shs], "lr": args.lr_shs, "name": "shs"},
          {"params": [palette_raw], "lr": args.lr_palette, "name": "palette_raw"},
      ])
    else:
      optimizer = optim.Adam([
          {"params": [palette_raw], "lr": args.lr_palette, "name": "palette_raw"},
      ])
    
    # Initial render and weight analysis
    print("\n" + "="*60)
    print("INITIAL STATE")
    print("="*60)
    
    with torch.no_grad():
        us = torch.zeros([pws.shape[0], 2], dtype=torch.float32, device='cuda')
        
        # Project and prepare for splatting
        us_proj, pcs, depths = gsc.project(pws, cam.Rcw, cam.tcw, cam.fx, cam.fy, cam.cx, cam.cy, False)
        cov3ds = gsc.computeCov3D(rots, scales, depths, False)[0]
        cov2ds = gsc.computeCov2D(cov3ds, pcs, cam.Rcw, depths, cam.fx, cam.fy, height, width, False)[0]
        cinv2ds, areas = gsc.inverseCov2D(cov2ds, depths, False)
        
        # Render image using sigmoid(palette_raw) which equals palette
        image_init = GSFunction.apply(pws, shs, torch.sigmoid(palette_raw), weights, alphas, scales, rots, us, cam)[0]
        initial_color = image_init[:, edit_y, edit_x]
        
        # Splat weights - no normalization
        weights_init = splat_weights(
          pws, weights, alphas, scales, rots, us_proj, cinv2ds, areas, depths,
          height, width, palette.shape[0]
        )
        
        print(f"Initial color at pixel: {initial_color * 255.}")
        print_pixel_weights(weights_init, edit_x, edit_y, palette.cpu(), "\nInitial ")
        
        # Save initial image
        image_init_np = image_init.permute(1, 2, 0).cpu().numpy()
        image_init_uint8 = (np.clip(image_init_np, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(image_init_uint8).save(os.path.join(args.dir, 'initial.png'))
    
    # Store initial parameters (in [0,1] space)
    palette_init = palette.clone().detach()
    shs_init = shs.clone().detach()
    
    # Optimization loop
    print(f"\n{'='*60}")
    print(f"OPTIMIZATION")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    converged = False
    final_iteration = 0
    
    for iteration in range(args.max_iters):
        optimizer.zero_grad()
      
        us = torch.zeros([pws.shape[0], 2], dtype=torch.float32, device='cuda', requires_grad=True)
        # Use sigmoid(palette_raw) in forward pass
        image = GSFunction.apply(pws, shs, torch.sigmoid(palette_raw), weights, alphas, scales, rots, us, cam)[0]
        
        # Pixel loss
        current_color = image[:, edit_y, edit_x]
        pixel_loss = ((current_color - target) ** 2).mean()
      
        # Regularizations (compare sigmoid(palette_raw) with palette_init, excluding frozen colors)
        palette_reg_l21 = args.palette_reg * l21_sparsity_loss(
            torch.sigmoid(palette_raw), palette_init, frozen_mask=frozen_mask if len(freeze_indices) > 0 else None
        )
      
        # SH regularization (only compute if optimizing SH)
        shs_change = torch.norm(shs - shs_init, p=2)
          
        # Total loss
        loss = pixel_loss + palette_reg_l21 + args.shs_reg * shs_change
      
        loss.backward()
        optimizer.step()
      
        # CRITICAL: Reset frozen palette colors after optimizer step (only if there are frozen colors)
        if len(freeze_indices) > 0:
            with torch.no_grad():
                palette_raw[frozen_mask] = palette_raw_init[frozen_mask]
          
        # Check convergence
        with torch.no_grad():
            current_lab = rgb_to_lab(current_color)
            target_lab = rgb_to_lab(target)
            delta_e = torch.norm(current_lab - target_lab).item()
          
            palette_diff = torch.norm(torch.sigmoid(palette_raw) - palette_init).item()
            shs_diff = torch.norm(shs - shs_init).item()
              
            # Count changed colors (excluding frozen)
            palette_changes_per_color = torch.norm(torch.sigmoid(palette_raw) - palette_init, p=2, dim=1)
            if len(freeze_indices) > 0:
                palette_changes_per_color[frozen_mask] = 0  # Exclude frozen colors from count
            num_changed = (palette_changes_per_color > 0.01).sum().item()
          
            if iteration % 10 == 0 or iteration == args.max_iters - 1:
                print(f"Iter {iteration:3d}: Loss={loss.item():.6f}, Pixel={pixel_loss.item():.6f}, "
                      f"Pal Δ={palette_diff:.4f} ({num_changed} colors), SH Δ={shs_diff:.4f}, ΔE={delta_e:.4f}")
              
            if delta_e < args.jnd_threshold:
                converged = True
                final_iteration = iteration
                print(f"\n✓ Converged at iteration {iteration}! ΔE={delta_e:.4f} < {args.jnd_threshold}")
                break
    
    if not converged:
        final_iteration = args.max_iters - 1
        print(f"\nReached maximum iterations ({args.max_iters})")
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # Final render and weight analysis
    print(f"\n{'='*60}")
    print("FINAL STATE")
    print(f"{'='*60}")
    
    with torch.no_grad():
        us = torch.zeros([pws.shape[0], 2], dtype=torch.float32, device='cuda')
        
        # Project and prepare for splatting
        us_proj, pcs, depths = gsc.project(pws, cam.Rcw, cam.tcw, cam.fx, cam.fy, cam.cx, cam.cy, False)
        cov3ds = gsc.computeCov3D(rots, scales, depths, False)[0]
        cov2ds = gsc.computeCov2D(cov3ds, pcs, cam.Rcw, depths, cam.fx, cam.fy, height, width, False)[0]
        cinv2ds, areas = gsc.inverseCov2D(cov2ds, depths, False)
        
        # Render final image (use sigmoid)
        image_final = GSFunction.apply(pws, shs, torch.sigmoid(palette_raw), weights, alphas, scales, rots, us, cam)[0]
        final_color = image_final[:, edit_y, edit_x]
        
        # Splat final weights
        weights_final = splat_weights(
            pws, weights, alphas, scales, rots, us_proj, cinv2ds, areas, depths,
            height, width, palette.shape[0]
        )
        
        # Final metrics
        final_lab = rgb_to_lab(final_color)
        target_lab = rgb_to_lab(target)
        final_delta_e = torch.norm(final_lab - target_lab).item()
        
        print(f"\nOptimization completed in {elapsed_time:.2f}s ({final_iteration + 1} iterations)")
        print(f"Final color at pixel: {final_color * 255.}")
        print(f"Target color: {target * 255.}")
        print(f"ΔE: {final_delta_e:.4f}, Converged: {'✓ Yes' if converged else '✗ No'}")
        
        print_pixel_weights(weights_final, edit_x, edit_y, palette_raw.cpu(), "\nFinal ")
        
        # Parameter changes summary
        palette_total_change = torch.norm(torch.sigmoid(palette_raw) - palette_init).item()
        shs_total_change = torch.norm(shs - shs_init).item()
        
        print(f"\n{'='*60}")
        print("PARAMETER CHANGES")
        print(f"{'='*60}")
        print(f"Palette total change (L2): {palette_total_change:.4f}")
        print(f"SH total change (L2): {shs_total_change:.4f}")
        print(f"\nPer-color palette changes:")
        for i in range(palette.shape[0]):
            init_color = palette_init[i] * 255.
            final_color_pal = torch.sigmoid(palette_raw[i]) * 255.
            change = torch.norm(torch.sigmoid(palette_raw[i]) - palette_init[i]).item()
            
            status = " (FROZEN)" if (len(freeze_indices) > 0 and frozen_mask[i]) else ""
            if change > 0.001 or (len(freeze_indices) > 0 and frozen_mask[i]):
                print(f"  Color {i}: Δ={change:.4f}{status}")
                print(f"    Initial: RGB[{init_color[0]:.0f}, {init_color[1]:.0f}, {init_color[2]:.0f}]")
                print(f"    Final:   RGB[{final_color_pal[0]:.0f}, {final_color_pal[1]:.0f}, {final_color_pal[2]:.0f}]")
        
        # Save final palette
        palette_final_np = torch.sigmoid(palette_raw).cpu().numpy()
        palette_final_img = np.clip(palette2swatch(palette_final_np) * 255., 0, 255).astype(np.uint8)
        save_image_to_file(palette_final_img, os.path.join(args.dir, 'palette_final.png'), clobber=True)
        print(f"\nSaved final palette to {args.dir}/palette_final.png")
        
        # Save final image
        image_final_np = image_final.permute(1, 2, 0).cpu().numpy()
        image_final_uint8 = (np.clip(image_final_np, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(image_final_uint8).save(os.path.join(args.dir, 'edited.png'))
        
        # Comparison plot
        # Save comparison with palettes
        fig = plt.figure(figsize=(14, 9))
      
        # Create grid for layout: 2 main images + 2 palette rows + info
        gs = fig.add_gridspec(3, 2, height_ratios=[6, 1, 1], hspace=0.15, wspace=0.1)
      
        # Plot initial image
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(image_init_uint8)
        ax0.plot(edit_x, edit_y, 'r+', markersize=20, markeredgewidth=3)
        ax0.set_title(f'Initial\nPixel: [{initial_color[0]*255:.0f}, {initial_color[1]*255:.0f}, {initial_color[2]*255:.0f}]', 
                      fontsize=12, fontweight='bold')
        ax0.axis('off')
      
        # Plot edited image
        ax1 = fig.add_subplot(gs[0, 1])
        ax1.imshow(image_final_uint8)
        ax1.plot(edit_x, edit_y, 'g+', markersize=20, markeredgewidth=3)
        ax1.set_title(f'Edited (ΔE={final_delta_e:.2f})\nPixel: [{final_color[0]*255:.0f}, {final_color[1]*255:.0f}, {final_color[2]*255:.0f}]', 
                      fontsize=12, fontweight='bold')
        ax1.axis('off')
      
        # Get TRUE palette colors (after sigmoid) for display
        palette_init_true = palette_init.cpu().numpy()  # True color used in rendering
        palette_final_true = torch.sigmoid(palette_raw).cpu().numpy()  # True color used in rendering
      
        # Add initial palette below initial image
        ax_pal_init = fig.add_subplot(gs[1, 0])
        palette_init_img = np.ones((50, palette_init_true.shape[0] * 80, 3))
        for i, color in enumerate(palette_init_true):
            palette_init_img[:, i*80:(i+1)*80] = color
        ax_pal_init.imshow(palette_init_img)
        ax_pal_init.set_title('Initial Palette (True Colors)', fontsize=10)
        ax_pal_init.axis('off')
      
        # Add final palette below edited image (with frozen markers)
        ax_pal_final = fig.add_subplot(gs[1, 1])
        palette_final_img = np.ones((50, palette_final_true.shape[0] * 80, 3))
        for i, color in enumerate(palette_final_true):
            palette_final_img[:, i*80:(i+1)*80] = color
            # Add border for frozen colors
            if len(freeze_indices) > 0 and frozen_mask[i].item():
                palette_final_img[:3, i*80:(i+1)*80] = [1, 0, 0]  # Red top border
                palette_final_img[-3:, i*80:(i+1)*80] = [1, 0, 0]  # Red bottom border
                palette_final_img[:, i*80:i*80+3] = [1, 0, 0]  # Red left border
                palette_final_img[:, (i+1)*80-3:(i+1)*80] = [1, 0, 0]  # Red right border
        ax_pal_final.imshow(palette_final_img)
        title_suffix = " (Red border = Frozen)" if len(freeze_indices) > 0 else ""
        ax_pal_final.set_title(f'Final Palette{title_suffix}', fontsize=10)
        ax_pal_final.axis('off')
      
        # Add info text at the bottom
        ax_info = fig.add_subplot(gs[2, :])
        ax_info.axis('off')
      
        freeze_text = f"Frozen colors: {freeze_indices}" if len(freeze_indices) > 0 else "No frozen colors"
        info_text = (
            f"Target Color: [{target[0]*255:.0f}, {target[1]*255:.0f}, {target[2]*255:.0f}]\n"
            f"Time: {elapsed_time:.2f}s ({final_iteration + 1} iterations) | "
            f"Converged: {'✓ Yes' if converged else '✗ No'} | "
            f"Palette Δ: {palette_total_change:.4f} | SH Δ: {shs_total_change:.4f}\n"
            f"Resolution: {width}x{height} (scale: {args.resize}) | {freeze_text}"
        )
      
        ax_info.text(0.5, 0.5, info_text, ha='center', va='center', fontsize=11,
                    transform=ax_info.transAxes,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
      
        # Add color swatches (Initial, Target, Final) at the very bottom
        swatch_height = 0.04
        swatch_y = 0.02
        swatch_width = 0.06
        swatch_spacing = 0.09
      
        # Initial color swatch
        initial_color_np = initial_color.cpu().numpy()
        rect_init = plt.Rectangle((0.5 - swatch_spacing, swatch_y), swatch_width, swatch_height,
                                  facecolor=initial_color_np, edgecolor='black', linewidth=2,
                                  transform=fig.transFigure)
        fig.add_artist(rect_init)
        fig.text(0.5 - swatch_spacing + swatch_width/2, swatch_y - 0.01, 'Initial', 
                ha='center', va='top', fontsize=8, transform=fig.transFigure)
      
        # Target color swatch
        target_np = target.cpu().numpy()
        rect_target = plt.Rectangle((0.5, swatch_y), swatch_width, swatch_height,
                                    facecolor=target_np, edgecolor='black', linewidth=2,
                                    transform=fig.transFigure)
        fig.add_artist(rect_target)
        fig.text(0.5 + swatch_width/2, swatch_y - 0.01, 'Target', 
                ha='center', va='top', fontsize=8, transform=fig.transFigure)
      
        # Final color swatch
        final_color_np = final_color.cpu().numpy()
        rect_final = plt.Rectangle((0.5 + swatch_spacing, swatch_y), swatch_width, swatch_height,
                                  facecolor=final_color_np, edgecolor='black', linewidth=2,
                                  transform=fig.transFigure)
        fig.add_artist(rect_final)
        fig.text(0.5 + swatch_spacing + swatch_width/2, swatch_y - 0.01, 'Final', 
                ha='center', va='top', fontsize=8, transform=fig.transFigure)
      
        plt.savefig(os.path.join(args.dir, 'comparison.png'), dpi=150, bbox_inches='tight')
        plt.close()
      
        print(f"Comparison saved to {args.dir}/comparison.png")
        
    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}")