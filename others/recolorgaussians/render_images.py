import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

import os
import sys
import json
from skimage.color import lab2rgb

from gsplat.gau_io import *
from gsplat.gausplat import *
from gsplat.simplepalettes import *
import gsplatcu as gsc

import cv2

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gs", help="the input 3d gaussians path")
    parser.add_argument("--mlp", help="the input MLP path (for rg method)", default=None)
    parser.add_argument("--cam", help="the input camera json path")
    parser.add_argument("--dir", help="the output image path")
    parser.add_argument("--range", help="the range of views for rendering")
    parser.add_argument("--resize", type=float, default=1.0, 
                       help="resize factor for image resolution (e.g., 0.5 for half resolution)")
    parser.add_argument("--focal-scale", type=float, default=None,
                       help="separate scale factor for focal length (if None, uses --resize value)")
    parser.add_argument("--method", default="pg", choices=["pg", "rg"], help="pg=PaletteGaussian, rg=RecolorGaussian")
    parser.add_argument("--use_offsets", action='store_true', help="Use neural offsets for rg (requires MLP)")
    parser.add_argument("--edit", action='store_true', help="Create edited rendering for comparison")
    parser.add_argument("--edit_ind", type=int, default=0, help="Palette index for editing")
    parser.add_argument("--num_bases", type=int, default=8, help="number of neural bases (rg only)")
    parser.add_argument("--num_palette", type=int, default=5, help="number of palette colors")
    args = parser.parse_args()
    
    # Use resize value for focal scale if not separately specified
    focal_scale = args.focal_scale if args.focal_scale is not None else args.resize
    
    print(f"Resolution scale: {args.resize}")
    print(f"Focal length scale: {focal_scale}")
    
    # Create the directory if it doesn't exist
    if not os.path.exists(args.dir):
        os.makedirs(args.dir)
        print(f"Directory '{args.dir}' created!")
    else:
        print(f"Directory '{args.dir}' already exists.")
    
    # Load Gaussian data
    if args.gs:
        ply_fn = args.gs
        print("Try to load %s ..." % ply_fn)
        gs = np.load(ply_fn)
    
    # Load camera info
    with open(args.cam, "r") as file:
        cameras = json.load(file)
    
    pws = torch.from_numpy(gs['pws']).type(torch.float32).to('cuda')
    rots = torch.from_numpy(gs['rots']).type(torch.float32).to('cuda')
    scales = torch.from_numpy(gs['scales']).type(torch.float32).to('cuda')
    alphas = torch.from_numpy(gs['alphas']).type(torch.float32).to('cuda')
    
    mlp = None
    if args.method == "pg":
        # PaletteGaussian: has SH and RGB palette
        shs = torch.from_numpy(gs['shs']).type(torch.float32).to('cuda')
        palette = torch.from_numpy(gs['palette']).type(torch.float32).to('cuda')
        weights = torch.from_numpy(gs['weights']).type(torch.float32).to('cuda')
        print('Trained palette (RGB):\n', palette * 255.)
        print('Weights:\n', weights)
        
        # editing for comparison
        if args.edit:
            #ind = args.edit_ind
            #new_color = torch.tensor([255, 122, 0])
            #palette[ind, :] = new_color / 255.
            
            #palette[-3, :] = torch.tensor([74, 28, 0]) / 255.
            #print('------------------------hree')
            palette[-2, :] = torch.tensor([255, 0, 0]) / 255.
            
        # Save palette
        palette_img = np.clip(0, 255, palette2swatch(palette.cpu().numpy()) * 255.).astype(np.uint8)
        save_image_to_file(palette_img, 'palette.png', clobber=True)
        
    else:  # rg
        # RecolorGaussian: has LAB palette, no SH
        palette_lab = torch.from_numpy(gs['palette_lab']).type(torch.float32).to('cuda')
        weights = torch.from_numpy(gs['weights']).type(torch.float32).to('cuda')
        
        # Load MLP if using offsets
        if args.use_offsets:
            if args.mlp is None:
                # Try to auto-detect MLP file
                mlp_path = args.gs.replace('.npz', '_mlp.pth')
            else:
                mlp_path = args.mlp
            
            if os.path.exists(mlp_path):
                from gsplat.gsmodel_rg import NeuralBasisMLP
                mlp = NeuralBasisMLP(num_bases=args.num_bases, num_palette=args.num_palette).to('cuda')
                mlp.load_state_dict(torch.load(mlp_path))
                mlp.eval()
                print(f"Loaded MLP from {mlp_path}")
                
                # Also load f coefficients
                f = torch.from_numpy(gs['f']).type(torch.float32).to('cuda')
                delta_A = torch.from_numpy(gs['delta_A']).type(torch.float32).to('cuda')
                delta_B = torch.from_numpy(gs['delta_B']).type(torch.float32).to('cuda')
            else:
                print(f"Warning: MLP file not found at {mlp_path}, rendering without offsets")
                args.use_offsets = False
        
        print('Trained palette (LAB normalized):\n', palette_lab)
        print('Weights:\n', weights)
        
        # editing for comparison
        if args.edit:
            print('------------------------hree')
            ind = args.edit_ind
            #new_color = torch.tensor([100, 113, 112])
            print(palette_lab[-1,0]*100, palette_lab[-1,1]*255-128, palette_lab[-1,0]*255-128)
            new_color = torch.tensor([95, -7, 19])
            palette_lab[ind, :] = torch.tensor([new_color[0] / 100, (new_color[1]+128.)/255., (new_color[2]+128.)/255.])
                
        # Convert LAB palette to RGB for visualization
        L = palette_lab[:, 0] * 100.0
        A = palette_lab[:, 1] * 255.0 - 128.0
        B = palette_lab[:, 2] * 255.0 - 128.0
        palette_lab_unnorm = torch.stack([L, A, B], dim=-1).cpu().numpy()
        palette_rgb = lab2rgb(palette_lab_unnorm.reshape(-1, 1, 3)).reshape(-1, 3)
        print('Trained palette (RGB):\n', palette_rgb * 255.)
        
        # Save palette
        palette_img = np.clip(0, 255, palette2swatch(palette_rgb) * 255.).astype(np.uint8)
        save_image_to_file(palette_img, 'palette.png', clobber=True)
    
    print("\n=== Gaussian Model Debug Info ===")
    print(f"Number of Gaussians: {pws.shape[0]}")
    print(f"Means3D: mean={pws.mean(dim=0)}, std={pws.std(dim=0)}")
    print(f"Scales: mean={scales.mean(dim=0)}, std={scales.std(dim=0)}")
    print(f"Rotations: mean={rots.mean(dim=0)}, std={rots.std(dim=0)}")
    print(f"Opacity: mean={alphas.mean().item():.4f}, std={alphas.std().item():.4f}")
    
    # Parse range
    lr, rr = args.range.split(',')
    start_idx = int(lr)
    end_idx = int(rr)
    
    # Get first camera to initialize video writer
    first_cam = cameras[start_idx]
    video_width = int(first_cam['width'] * args.resize)
    video_height = int(first_cam['height'] * args.resize)
    
    # -------------------------
    # Init video writer
    # -------------------------
    video_path = os.path.join(args.dir, "output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 30, (video_width, video_height))
    
    views_to_store = [i for i in range(start_idx, end_idx + 1)]
    
    for i in range(start_idx, end_idx + 1):
        c = cameras[i]
        print('--- process image ' + c['img_name'] + ' ---')
        
        # Read camera parameters from JSON
        # Resolution: scaled by --resize
        width = int(c['width'] * args.resize)
        height = int(c['height'] * args.resize)
        
        # Focal length: scaled by --focal-scale (or --resize if not specified)
        fx = c['fx'] * focal_scale
        fy = c['fy'] * focal_scale
        
        # Principal point: scaled with resolution
        cx = width / 2.0
        cy = height / 2.0
        
        # Load camera extrinsics
        tcw = torch.from_numpy(np.array(c['tcw'])).type(torch.float32).to('cuda')
        Rcw = torch.from_numpy(np.array(c['rotation']).T).type(torch.float32).to('cuda')
        
        twc = torch.linalg.inv(Rcw) @ (-tcw)
        
        if i == start_idx:
            print(f"\nCamera Parameters:")
            print(f"  Image Size: {width} x {height} (original: {c['width']} x {c['height']})")
            print(f"  fx: {fx:.4f} (original: {c['fx']:.4f}), fy: {fy:.4f} (original: {c['fy']:.4f})")
            print(f"  cx: {cx:.4f}, cy: {cy:.4f}")
            print(f"  Resolution scale: {args.resize}")
            print(f"  Focal scale: {focal_scale}")
            print(f"  Rcw:\n{Rcw}")
            print(f"  tcw: {tcw}")
            print(f"  twc: {twc}")
            
        # step1. Transform pw to camera frame and project to image
        us, pcs, depths = gsc.project(pws, Rcw, tcw, fx, fy, cx, cy, False)
        
        # step2. Calculate the 3d Gaussian
        cov3ds = gsc.computeCov3D(rots, scales, depths, False)[0]
        
        # step3. Project the 3D Gaussian to 2d image
        cov2ds = gsc.computeCov2D(cov3ds, pcs, Rcw, depths, fx, fy, height, width, False)[0]
        
        # step4. Get colors
        if args.method == "pg":
            # PaletteGaussian: specular (SH) + diffuse (palette)
            colors_spec = gsc.sh2Color_2nd(shs, pws, twc, False)[0]
            colors_diff = torch.matmul(weights, palette)
            colors = colors_diff + colors_spec
        else:  # rg
            if args.use_offsets and mlp is not None:
                # RecolorGaussian with neural offsets (view-dependent)
                # Compute view directions
                view_dirs = pws - twc
                view_dirs = view_dirs / (torch.norm(view_dirs, dim=1, keepdim=True) + 1e-8)
                
                # Get neural bases from MLP
                with torch.no_grad():
                    neural_bases = mlp(view_dirs)  # (N, num_bases, num_palette)
                    
                # Compute delta_L
                delta_L = torch.einsum('nb,nbp->np', f, neural_bases)
                
                # Apply offsets to palette
                palette_expanded = palette_lab.unsqueeze(0).expand(pws.shape[0], -1, -1)
                palette_L = palette_expanded[..., 0] + delta_L
                palette_A = palette_expanded[..., 1] + delta_A
                palette_B = palette_expanded[..., 2] + delta_B
                palette_modified = torch.stack([palette_L, palette_A, palette_B], dim=-1)
                
                # Blend with weights
                colors = torch.einsum('np,npc->nc', weights, palette_modified)
            else:
                # RecolorGaussian without offsets (static palette)
                colors = torch.matmul(weights, palette_lab)
                
        # step5. Blend the 2d Gaussian to image
        cinv2ds, areas = gsc.inverseCov2D(cov2ds, depths, False)
        image = gsc.splat(height, width, 3, us, cinv2ds, alphas, depths, colors, areas)[0]
        
        # step6. Convert to displayable format
        image = image.permute(1, 2, 0).cpu().numpy()
        
        if args.method == "rg":
            # Convert LAB to RGB for display
            image_lab_unnorm = np.stack([
                image[..., 0] * 100.0,
                image[..., 1] * 255.0 - 128.0,
                image[..., 2] * 255.0 - 128.0
            ], axis=-1)
            image = lab2rgb(image_lab_unnorm)
        
        if i == start_idx:
            print(f"\nRendered image range: [{image.min():.4f}, {image.max():.4f}]")
            print(f"========================\n")
            
        # Convert to uint8 and save
        image_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        
        # Save specific views
        if i in views_to_store:
            filename = f'{c["img_name"]}.png'
            Image.fromarray(image_uint8).save(os.path.join(args.dir, filename))
            print(f"Saved view {i}: {filename}")
        
        # Resize if video dimensions differ (in case cameras have different resolutions)
        if image_uint8.shape[1] != video_width or image_uint8.shape[0] != video_height:
            image_uint8 = cv2.resize(image_uint8, (video_width, video_height))
            
        # Write to video (OpenCV expects BGR)
        out.write(cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR))
        
    out.release()
    print(f"\nVideo saved to {video_path}")