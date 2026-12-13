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
from pathlib import Path

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gs", help="the input 3d gaussians path")
    parser.add_argument("--mlp", help="the input MLP path (for rg method)", default=None)
    parser.add_argument("--data", help="path to dataset (Blender or COLMAP)", required=True)
    parser.add_argument("--dataset_type", default='auto', choices=['auto', 'blender', 'colmap'],
                       help="dataset type: auto (detect), blender, or colmap")
    parser.add_argument("--split", default='test', choices=['train', 'test', 'val'],
                       help="which split to render (for Blender) or test split (for COLMAP)")
    parser.add_argument("--dir", help="the output image path")
    parser.add_argument("--range", help="the range of views for rendering (e.g., '0,10'). If not specified, renders all views.")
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
    parser.add_argument("--fps", type=int, default=30, help="frames per second for video")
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
    
    # Auto-detect dataset type
    dataset_type = args.dataset_type
    if dataset_type == 'auto':
        if (Path(args.data) / 'transforms_train.json').exists():
            dataset_type = 'blender'
        elif (Path(args.data) / 'sparse' / '0').exists():
            dataset_type = 'colmap'
        else:
            raise ValueError(f"Cannot auto-detect dataset type for {args.data}")
    
    print(f"Dataset type: {dataset_type}")
    print(f"Split: {args.split}")
    
    # Load Gaussian data
    if args.gs:
        ply_fn = args.gs
        print("Try to load %s ..." % ply_fn)
        gs = np.load(ply_fn)
    
    # Load cameras based on dataset type
    if dataset_type == 'blender':
        # Load from transforms.json
        transform_file = f'transforms_{args.split}.json'
        transform_path = Path(args.data) / transform_file
        
        if not transform_path.exists():
            raise FileNotFoundError(f"Transform file not found: {transform_path}")
        
        print(f"\nLoading {transform_file}...")
        with open(transform_path, 'r') as f:
            meta = json.load(f)
        
        camera_angle_x = meta['camera_angle_x']
        frames = meta['frames']
        cameras = []
        
        # Get dimensions from first image
        first_frame = frames[0]
        file_path = first_frame['file_path']
        if not file_path.endswith('.png'):
            file_path += '.png'
        
        possible_paths = [
            Path(args.data) / file_path,
            Path(args.data) / file_path.replace('./', ''),
            Path(args.data) / Path(file_path).name,
        ]
        
        first_img_path = None
        for p in possible_paths:
            if p.exists():
                first_img_path = p
                break
        
        if first_img_path is None:
            raise FileNotFoundError(f"First image not found. Tried: {possible_paths}")
        
        first_img = Image.open(first_img_path)
        orig_width, orig_height = first_img.size
        
        # Build camera list from frames
        for idx, frame in enumerate(frames):
            file_path = frame['file_path']
            if not file_path.endswith('.png'):
                file_path += '.png'
            
            img_name = Path(file_path).stem
            
            # Camera intrinsics
            width = int(orig_width * args.resize)
            height = int(orig_height * args.resize)
            focal = 0.5 * width / np.tan(0.5 * camera_angle_x)
            fx = fy = focal * focal_scale / args.resize
            cx = width / 2.0
            cy = height / 2.0
            
            # Camera extrinsics (c2w -> w2c)
            c2w = np.array(frame['transform_matrix'], dtype=np.float32)
            c2w[:, 1:3] *= -1  # Blender to OpenGL
            w2c = np.linalg.inv(c2w)
            
            cameras.append({
                'img_name': img_name,
                'width': width,
                'height': height,
                'fx': fx,
                'fy': fy,
                'rotation': w2c[:3, :3].T,  # Store as transpose for later
                'tcw': w2c[:3, 3].tolist()
            })
        
    else:  # colmap
        # Load from camera JSON (original format)
        cam_path = Path(args.data) / 'cameras.json'
        if not cam_path.exists():
            raise FileNotFoundError(f"Camera file not found: {cam_path}")
        
        with open(cam_path, "r") as file:
            cameras = json.load(file)
        
        # Apply resize and focal scale to all cameras
        for c in cameras:
            c['width'] = int(c['width'] * args.resize)
            c['height'] = int(c['height'] * args.resize)
            c['fx'] = c['fx'] * focal_scale
            c['fy'] = c['fy'] * focal_scale
    
    print(f"Loaded {len(cameras)} cameras")
    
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
            ind = -1
            new_color = torch.tensor([255, 63, 0])
            #palette[ind, :] = new_color / 255.
            palette[-2, :] = torch.tensor([30, 0, 137]) / 255.
            palette[0, :] = torch.tensor([138, 247, 198]) / 255.
            
        # Save palette
        palette_img = np.clip(0, 255, palette2swatch(palette.cpu().numpy()) * 255.).astype(np.uint8)
        save_image_to_file(palette_img, os.path.join(args.dir, 'palette.png'), clobber=True)
        
    else:  # rg
        # RecolorGaussian: has LAB palette, no SH
        palette_lab = torch.from_numpy(gs['palette_lab']).type(torch.float32).to('cuda')
        weights = torch.from_numpy(gs['weights']).type(torch.float32).to('cuda')
        
        # Load MLP if using offsets
        if args.use_offsets:
            if args.mlp is None:
                mlp_path = args.gs.replace('.npz', '_mlp.pth')
            else:
                mlp_path = args.mlp
            
            if os.path.exists(mlp_path):
                from gsplat.gsmodel_rg import NeuralBasisMLP
                mlp = NeuralBasisMLP(num_bases=args.num_bases, num_palette=args.num_palette).to('cuda')
                mlp.load_state_dict(torch.load(mlp_path))
                mlp.eval()
                print(f"Loaded MLP from {mlp_path}")
                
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
            ind = args.edit_ind
            new_color = torch.tensor([83, 105, 107])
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
        save_image_to_file(palette_img, os.path.join(args.dir, 'palette.png'), clobber=True)
    
    print("\n=== Gaussian Model Debug Info ===")
    print(f"Number of Gaussians: {pws.shape[0]}")
    print(f"Means3D: mean={pws.mean(dim=0)}, std={pws.std(dim=0)}")
    print(f"Scales: mean={scales.mean(dim=0)}, std={scales.std(dim=0)}")
    print(f"Rotations: mean={rots.mean(dim=0)}, std={rots.std(dim=0)}")
    print(f"Opacity: mean={alphas.mean().item():.4f}, std={alphas.std().item():.4f}")
    
    # Parse range
    if args.range:
        lr, rr = args.range.split(',')
        start_idx = int(lr)
        end_idx = int(rr)
    else:
        start_idx = 0
        end_idx = len(cameras) - 1
    
    print(f"\nRendering frames {start_idx} to {end_idx}")
    
    # Get first camera to initialize video writer
    first_cam = cameras[start_idx]
    video_width = first_cam['width']
    video_height = first_cam['height']
    
    # -------------------------
    # Init video writer
    # -------------------------
    video_filename = f"output_{args.split}.mp4" if dataset_type == 'blender' else "output.mp4"
    video_path = os.path.join(args.dir, video_filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, args.fps, (video_width, video_height))
    
    views_to_store = [13, 39, 47, 50, 68] #if end_idx > 277 else [start_idx]
    
    for i in range(start_idx, end_idx + 1):
        c = cameras[i]
        print(f'[{i-start_idx+1}/{end_idx-start_idx+1}] process image {c["img_name"]} ---')
        
        # Camera parameters (already scaled)
        width = c['width']
        height = c['height']
        fx = c['fx']
        fy = c['fy']
        cx = width / 2.0
        cy = height / 2.0
        
        # Load camera extrinsics
        tcw = torch.from_numpy(np.array(c['tcw'])).type(torch.float32).to('cuda')
        Rcw = torch.from_numpy(np.array(c['rotation']).T).type(torch.float32).to('cuda')
        
        twc = torch.linalg.inv(Rcw) @ (-tcw)
        
        if i == start_idx:
            print(f"\nCamera Parameters:")
            print(f"  Image Size: {width} x {height}")
            print(f"  fx: {fx:.4f}, fy: {fy:.4f}")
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
                view_dirs = pws - twc
                view_dirs = view_dirs / (torch.norm(view_dirs, dim=1, keepdim=True) + 1e-8)
                
                with torch.no_grad():
                    neural_bases = mlp(view_dirs)
                    
                delta_L = torch.einsum('nb,nbp->np', f, neural_bases)
                
                palette_expanded = palette_lab.unsqueeze(0).expand(pws.shape[0], -1, -1)
                palette_L = palette_expanded[..., 0] + delta_L
                palette_A = palette_expanded[..., 1] + delta_A
                palette_B = palette_expanded[..., 2] + delta_B
                palette_modified = torch.stack([palette_L, palette_A, palette_B], dim=-1)
                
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
        
        # Resize if video dimensions differ
        if image_uint8.shape[1] != video_width or image_uint8.shape[0] != video_height:
            image_uint8 = cv2.resize(image_uint8, (video_width, video_height))
            
        # Write to video (OpenCV expects BGR)
        out.write(cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR))
        
    out.release()
    print(f"\n{'='*60}")
    print(f"Rendering complete!")
    print(f"Video saved to: {video_path}")
    print(f"Individual frames saved to: {args.dir}")
    print(f"Total frames rendered: {end_idx - start_idx + 1}")
    print(f"{'='*60}")