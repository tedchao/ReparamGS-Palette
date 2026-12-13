import torch
import numpy as np
from PIL import Image
import os
import json
import gsplatcu as gsc
from gsplat.simplepalettes import *
import cv2


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gs",          required=True, help="finetuned_palette.npy path")
    parser.add_argument("--cam",         required=True, help="camera json path")
    parser.add_argument("--dir",         required=True, help="output image directory")
    parser.add_argument("--range",       required=True, help="view range e.g. 0,10")
    parser.add_argument("--resize_rate", type=float, default=1.0)
    parser.add_argument("--focal_scale", type=float, default=None)
    parser.add_argument("--fps",         type=int,   default=30)
    parser.add_argument("--white_bg",    action="store_true",
                        help="composite over white using accumulated alpha (Blender-trained models)")
    args = parser.parse_args()

    focal_scale = args.focal_scale if args.focal_scale is not None else args.resize_rate
    os.makedirs(args.dir, exist_ok=True)

    # ── Load finetuned representation ─────────────────────────────
    print(f"Loading {args.gs} ...")
    gs = np.load(args.gs, allow_pickle=True).item()

    pws    = torch.from_numpy(gs['pw']).float().cuda()
    rots   = torch.from_numpy(gs['rot']).float().cuda()
    scales = torch.from_numpy(gs['scale']).float().cuda()
    alphas = torch.from_numpy(gs['alpha']).float().cuda()

    palette = gs['palette']

    # manual edit example
    
    #palette[-1, :] = np.array([201, 105, 179]) / 255.
    #palette[3, :] = np.array([31, 66, 25]) / 255.

    print('Palette RGB:\n', palette)
    palette_img = np.clip(palette2swatch(palette) * 255., 0, 255).astype(np.uint8)
    save_image_to_file(palette_img, os.path.join(args.dir, 'palette.png'), clobber=True)

    P_full = torch.from_numpy(palette).float().cuda()
    splat_dim = P_full.shape[0]

    if gs.get('low_rank', False):
        low_shs_w  = torch.from_numpy(gs['low_shs_w']).float().cuda()
        high_shs_A = torch.from_numpy(gs['high_shs_A']).float().cuda()
        high_shs_B = torch.from_numpy(gs['high_shs_B']).float().cuda()
        N = low_shs_w.shape[0]
        P = int(gs['reshape_P']); Q = int(gs['reshape_Q'])
        high_shs = (high_shs_A.unsqueeze(2) *
                    high_shs_B.unsqueeze(1)).reshape(N, -1)
        shs_w = torch.cat([low_shs_w, high_shs], dim=1)
        print(f"  Finetuned palette (low-rank {P}x{Q}) — {splat_dim} colors")
    else:
        shs_w = torch.from_numpy(gs['shs_w']).float().cuda()
        N     = shs_w.shape[0]

    num_sh = shs_w.shape[1] // splat_dim
    print(f"  Gaussians: {N:,} | Palette: {splat_dim} colors")

    # Bake palette into color SH
    shs_w_rs  = shs_w.reshape(N, num_sh, splat_dim)
    shs_baked = torch.einsum('nlk,kc->nlc', shs_w_rs, P_full)
    shs_baked = shs_baked.reshape(N, num_sh * 3).contiguous()
    print(f"  shs_baked: {tuple(shs_baked.shape)}")

    with open(args.cam, "r") as f:
        camera = json.load(f)

    lr, rr = int(args.range.split(',')[0]), int(args.range.split(',')[1])
    frame_paths = []

    with torch.no_grad():
        for i in range(lr, rr + 1):
            c = camera[i]
            print(f"Rendering {c['img_name']} ...")

            width  = int(c['width']  * args.resize_rate)
            height = int(c['height'] * args.resize_rate)
            fx = c['fx'] * focal_scale
            fy = c['fy'] * focal_scale
            cx = width  / 2.0
            cy = height / 2.0

            tcw = torch.from_numpy(np.array(c['tcw'])).float().cuda()
            Rcw = torch.from_numpy(np.array(c['rotation']).T).float().cuda()
            twc = torch.linalg.inv(Rcw) @ (-tcw)

            us, pcs, depths = gsc.project(pws, Rcw, tcw, fx, fy, cx, cy, False)
            cov3ds,         = gsc.computeCov3D(rots, scales, depths, False)
            cov2ds,         = gsc.computeCov2D(cov3ds, pcs, Rcw, depths,
                                                fx, fy, height, width, False)
            cinv2ds, areas  = gsc.inverseCov2D(cov2ds, depths, False)

            colors,         = gsc.sh2Color(shs_baked, pws, twc, False)

            # splat_color returns (image, contrib, final_tau, ...)
            splat_out = gsc.splat_color(height, width,
                                         us, cinv2ds, alphas, depths,
                                         colors, areas)
            image     = splat_out[0]    # (3, H, W) — premultiplied
            final_tau = splat_out[2]    # (H, W)

            if args.white_bg:
                image = image + final_tau.unsqueeze(0)

            img_np = (image.permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
            out_path = os.path.join(args.dir, c['img_name'] + '.png')
            Image.fromarray(img_np).save(out_path)
            frame_paths.append((out_path, height, width))

    print(f"\nCreating video from {len(frame_paths)} frames ...")
    _, H, W = frame_paths[0]
    video_path = os.path.join(args.dir, 'render.mp4')
    writer = cv2.VideoWriter(video_path,
                             cv2.VideoWriter_fourcc(*'mp4v'),
                             args.fps, (W, H))
    for path, _, _ in frame_paths:
        writer.write(cv2.imread(path))
    writer.release()

    print(f"Video saved to {video_path}")
    print(f"Done. {len(frame_paths)} frames saved to {args.dir}")