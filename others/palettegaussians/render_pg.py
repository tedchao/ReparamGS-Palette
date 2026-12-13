"""
Render PaletteGaussian frames from a trained checkpoint.

Workflow:
  1. Load the .npz produced by train-pg.py + the matching _mlp.pt
  2. Reconstruct the HashWeightField, query it once per Gaussian to bake
     palette weights, then drop the MLP from memory.
  3. For each requested camera, splat the scene and save the frame to disk.

Editing:
  --edit_palette R G B --edit_index K  swaps palette entry K to (R,G,B)/255
  before baking the diffuse colors. Multi-edit by repeating both flags.

Output: PNG frames in --dir, one per view. No video.
"""

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

import gsplatcu as gsc
from gsplat.simplepalettes import palette2swatch, save_image_to_file
from gsplat.gsmodel_pg import HashWeightField


def load_checkpoint(npz_path, mlp_path, num_palette, device='cuda'):
    """Load Gaussian params + the trained hash-MLP weights."""
    print(f"Loading {npz_path}")
    gs = np.load(npz_path)

    # Param key naming differs between snapshots; accept either form.
    def get(*names):
        for n in names:
            if n in gs.files:
                return torch.from_numpy(gs[n]).float().to(device)
        raise KeyError(f"None of {names} in {npz_path}; have {gs.files}")

    pws        = get('pws', 'pw')
    rots_raw   = get('rots_raw', 'rots', 'rot')
    scales_raw = get('scales_raw', 'scales', 'scale')
    alphas_raw = get('alphas_raw', 'alphas', 'alpha')
    shs        = get('shs', 'sh')
    palette_raw = get('palette_raw', 'palette')

    print(f"  Gaussians: {pws.shape[0]:,}")
    print(f"  SH coeffs: {shs.shape[1]} (expecting 15 for 2nd-order)")
    print(f"  Palette:   {palette_raw.shape[0]} colors")

    # Activate stored "raw" parameters back to splat-ready form.
    # (The training script saves the post-sigmoid/exp/normalize values
    # under the same names sometimes — handle both by sniffing range.)
    from gsplat.utils import get_alphas, get_scales, get_rots, get_palette

    # alphas: raw is logit, activated is sigmoid in (0,1)
    # save_pg_checkpoint stores already-activated values; trust them.
    if alphas_raw.dim() == 1:
      alphas_raw = alphas_raw.unsqueeze(1)
    alphas  = alphas_raw
    scales  = scales_raw
    rots    = rots_raw
    palette = palette_raw

    # Hash field: rebuild and load weights
    print(f"Loading MLP weights from {mlp_path}")
    mlp_state = torch.load(mlp_path, map_location=device)

    # AABB needs to match what the field was trained with. We reconstruct it
    # from saved buffers if present, else from the loaded point positions.
    if 'aabb_min' in mlp_state and 'aabb_max' in mlp_state:
        aabb = torch.stack([mlp_state['aabb_min'], mlp_state['aabb_max']], dim=0).to(device)
    else:
        from gsplat.gsmodel_pg import compute_scene_aabb
        aabb = compute_scene_aabb(pws)
        print("  WARNING: AABB not in MLP state dict; recomputed from points.")

    field = HashWeightField(num_palette=num_palette, scene_aabb=aabb).to(device)
    field.load_state_dict(mlp_state)
    field.eval()

    return {
        'pws': pws, 'shs': shs, 'palette': palette, 'palette_raw': palette_raw,
        'alphas': alphas, 'scales': scales, 'rots': rots,
        'field': field,
    }


def bake_weights(field, pws, chunk=200_000):
    """Query the hash MLP once per Gaussian, return (N, K) weights tensor."""
    print(f"Baking palette weights for {pws.shape[0]:,} Gaussians...")
    weights = []
    with torch.no_grad():
        for i in range(0, pws.shape[0], chunk):
            weights.append(field(pws[i:i+chunk]))
    weights = torch.cat(weights, dim=0)
    print(f"  weights shape: {tuple(weights.shape)}, range [{weights.min():.3f}, {weights.max():.3f}]")
    return weights


def apply_palette_edits(palette, edits):
    """edits: list of (index, R, G, B) tuples with R,G,B in [0,255]."""
    palette = palette.clone()
    for idx, r, g, b in edits:
        if not (0 <= idx < palette.shape[0]):
            print(f"  WARNING: edit index {idx} out of range [0,{palette.shape[0]-1}], skipping")
            continue
        palette[idx] = torch.tensor([r, g, b], device=palette.device).float() / 255.0
        print(f"  palette[{idx}] -> ({r}, {g}, {b})")
    return palette


def render_one(pws, shs, alphas, scales, rots, weights, palette, cam, device='cuda'):
    """Splat a single view, return uint8 (H, W, 3) RGB image on CPU."""
    Rcw = cam['Rcw']; tcw = cam['tcw']; twc = cam['twc']
    fx = cam['fx']; fy = cam['fy']; cx = cam['cx']; cy = cam['cy']
    H = cam['height']; W = cam['width']

    us, pcs, depths = gsc.project(pws, Rcw, tcw, fx, fy, cx, cy, False)
    cov3ds = gsc.computeCov3D(rots, scales, depths, False)[0]
    cov2ds = gsc.computeCov2D(cov3ds, pcs, Rcw, depths, fx, fy, H, W, False)[0]

    # Diffuse: c_d = W @ P (baked weights, current palette)
    colors_diff = weights @ palette

    # Specular: 2nd-order SH from view dir
    colors_spec = gsc.sh2Color_2nd(shs, pws, twc, False)[0]

    colors = colors_diff + colors_spec

    cinv2ds, areas = gsc.inverseCov2D(cov2ds, depths, False)
    image = gsc.splat(H, W, 3, us, cinv2ds, alphas, depths, colors, areas)[0]

    # gsc.splat returns (3, H, W); convert to (H, W, 3) uint8 RGB.
    image = image.permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return (image * 255.0).astype(np.uint8)


def parse_camera(c, resize, focal_scale, device='cuda'):
    """Convert a camera dict from the JSON to splat-ready torch tensors."""
    width  = int(c['width']  * resize)
    height = int(c['height'] * resize)
    fx = c['fx'] * focal_scale
    fy = c['fy'] * focal_scale
    cx = width  / 2.0
    cy = height / 2.0
    tcw = torch.tensor(c['tcw'], dtype=torch.float32, device=device)
    Rcw = torch.tensor(c['rotation'], dtype=torch.float32, device=device).T
    twc = torch.linalg.inv(Rcw) @ (-tcw)
    return {
        'Rcw': Rcw, 'tcw': tcw, 'twc': twc,
        'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
        'width': width, 'height': height,
        'name': c.get('img_name', f"view_{c.get('id', '?')}"),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gs",   required=True, help=".npz checkpoint from train-pg.py")
    p.add_argument("--mlp",  default=None,
                   help="MLP state-dict .pt (defaults to <gs>_mlp.pt)")
    p.add_argument("--cam",  required=True, help="camera JSON file")
    p.add_argument("--dir",  required=True, help="output directory for PNG frames")
    p.add_argument("--range", required=True, help="view range, e.g. '0,99'")
    p.add_argument("--num_palette", type=int, default=5)
    p.add_argument("--resize", type=float, default=1.0,
                   help="resolution scale (image dims multiplied by this)")
    p.add_argument("--focal_scale", type=float, default=None,
                   help="focal-length scale (defaults to --resize)")
    p.add_argument("--edit", type=str, action='append', default=[],
                   help="palette edit 'idx:R,G,B' in 0-255; repeatable. "
                        "e.g. --edit 2:255,140,50 --edit 3:0,80,200")
    p.add_argument("--save_palette", default="palette.png",
                   help="where to save the (possibly edited) palette swatch")
    return p.parse_args()


def parse_edit_strings(edits_raw):
    """'2:255,140,50' -> (2, 255, 140, 50)"""
    out = []
    for s in edits_raw:
        idx_part, rgb_part = s.split(":")
        idx = int(idx_part)
        r, g, b = (int(x) for x in rgb_part.split(","))
        out.append((idx, r, g, b))
    return out


def main():
    args = parse_args()
    device = 'cuda'
    focal_scale = args.focal_scale if args.focal_scale is not None else args.resize
    mlp_path = args.mlp or args.gs.replace(".npz", "_mlp.pt")

    os.makedirs(args.dir, exist_ok=True)

    # 1. Load checkpoint and bake.
    ckpt = load_checkpoint(args.gs, mlp_path, args.num_palette, device)
    
    print("Trained palette (RGB 0-255):")
    print((ckpt['palette'] * 255.).round().cpu().numpy().astype(int))

    weights = bake_weights(ckpt['field'], ckpt['pws'])
    del ckpt['field']                     # MLP is no longer needed
    torch.cuda.empty_cache()

    # 2. Apply any palette edits, then save the swatch.
    edits = parse_edit_strings(args.edit)
    palette = apply_palette_edits(ckpt['palette'], edits) if edits else ckpt['palette']

    swatch = np.clip(0, 255, palette2swatch(palette.cpu().numpy()) * 255.0).astype(np.uint8)
    save_image_to_file(swatch, args.save_palette, clobber=True)
    print(f"Palette swatch -> {args.save_palette}")

    # 3. Load cameras and render the requested range.
    with open(args.cam) as f:
        cameras = json.load(f)
    lo, hi = (int(x) for x in args.range.split(","))
    print(f"Rendering views [{lo}, {hi}] from {args.cam}")

    for i in range(lo, hi + 1):
        cam = parse_camera(cameras[i], args.resize, focal_scale, device)
        img = render_one(
            ckpt['pws'], ckpt['shs'], ckpt['alphas'], ckpt['scales'],
            ckpt['rots'], weights, palette, cam, device,
        )
        out_path = os.path.join(args.dir, f"{cam['name']}.png")
        Image.fromarray(img).save(out_path)
        print(f"  [{i:4d}] {out_path}  {img.shape[1]}x{img.shape[0]}")

    print(f"\nDone. {hi - lo + 1} frames saved to {args.dir}/")


if __name__ == "__main__":
    main()