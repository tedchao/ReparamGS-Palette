"""
Train PaletteGaussian Stage 1: scene reconstruction with palette decomposition.

Trains:
  - Per-Gaussian basics (positions, SH for specular, alphas, scales, rotations)
  - Global learnable palette
  - Hash-grid encoder + decoder MLP that produces per-Gaussian palette weights

Loss = dual color L2 (rendered + diffuse-only against GT)
     + DSSIM
     + sparsity (Eq. 11)
     + palette repulsion (anti-collapse; not in paper but addresses observed
       collapse of similar palette entries to identical colors)
"""

import os
import time
import argparse

import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt

from gsplat.simplepalettes import save_image_to_file, palette2swatch
from gsplat.gausplat_dataset import GSplatDataset
from gsplat.utils import *

from gsplat.gsmodel_pg import (
    GSModel,
    get_training_params,
    compute_scene_aabb,
    weights_sparsity_loss_pg,
    palette_repulsion_loss_pg,
    image_loss_pg,
)


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True, help="path to dataset")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--num_palette", type=int, default=5)
    p.add_argument("--sh_order", type=int, default=2,
                   help="SH order for specular (paper uses 2)")
    p.add_argument("--resize_rate", type=float, default=1.0)
    p.add_argument("--use_white_bg", action='store_true')
    p.add_argument("--lambda_sp", type=float, default=0.003,
                   help="sparsity weight (paper: 0.003)")
    p.add_argument("--lambda_dssim", type=float, default=0.2,
                   help="DSSIM weight (paper: 0.2)")
    p.add_argument("--lambda_rep", type=float, default=0.1,
                   help="palette repulsion weight (anti-collapse)")
    p.add_argument("--rep_min_dist", type=float, default=0.3,
                   help="min RGB distance between palette entries (in [0,1])")
    p.add_argument("--mlp_lr", type=float, default=1e-3,
                   help="LR for hash encoder + decoder MLP")
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--save_every", type=int, default=50,
                   help="checkpoint frequency in epochs")
    return p.parse_args()


def save_pg_checkpoint(fn, params, model, chunk=200_000):
    """Bake palette weights from the MLP and save Gaussian state to .npz."""
    pws = params["pws"]

    with torch.no_grad():
        weights_chunks = []
        for i in range(0, pws.shape[0], chunk):
            weights_chunks.append(model.weight_field(pws[i:i+chunk].detach()))
        weights = torch.cat(weights_chunks, dim=0).cpu().numpy()

    pws_np    = pws.detach().cpu().numpy()
    alphas_np = get_alphas(params["alphas_raw"]).detach().cpu().numpy().squeeze()
    scales_np = get_scales(params["scales_raw"]).detach().cpu().numpy()
    rots_np   = get_rots(params["rots_raw"]).detach().cpu().numpy()
    shs_np    = params["shs"].detach().cpu().numpy()
    palette_np = get_palette(params["palette_raw"]).detach().cpu().numpy()

    np.savez(
        fn,
        pws     = pws_np,
        shs     = shs_np,
        palette = palette_np,
        weights = weights,
        rots    = rots_np,
        scales  = scales_np,
        alphas  = alphas_np,
    )
    mlp_fn = fn.replace(".npz", "_mlp.pt")
    torch.save(model.weight_field.state_dict(), mlp_fn)
    return fn, mlp_fn


def main():
    args = parse_args()
    set_seed(args.seed)

    print(f"Loading dataset from {args.path}")
    gs_set = GSplatDataset(args.path,
                           resize_rate=args.resize_rate,
                           lab_space=False,
                           use_white_bg=args.use_white_bg)

    print("==== PaletteGaussian Stage 1 ====")
    print(f"  dataset:        {args.path}")
    print(f"  views:          {len(gs_set)}")
    print(f"  epochs:         {args.epochs}")
    print(f"  palette colors: {args.num_palette}")
    print(f"  SH order:       {args.sh_order}")
    print(f"  lambda_sp:      {args.lambda_sp}")
    print(f"  lambda_dssim:   {args.lambda_dssim}")
    print(f"  lambda_rep:     {args.lambda_rep}")
    print(f"  rep_min_dist:   {args.rep_min_dist}")
    print(f"  save_every:     {args.save_every}")
    print("==================================")

    params, adam_params = get_training_params(gs_set, args.sh_order, args.num_palette)
    scene_aabb = compute_scene_aabb(params["pws"].detach())

    max_steps = len(gs_set) * args.epochs
    model = GSModel(scene_size=gs_set.sence_size,
                    max_steps=max_steps,
                    num_palette=args.num_palette,
                    sh_order=args.sh_order,
                    scene_aabb=scene_aabb)

    adam_params.append({
        "params": list(model.weight_field.parameters()),
        "lr": args.mlp_lr,
        "name": "weight_field",
    })

    optimizer = optim.Adam(adam_params, lr=0.0, eps=1e-15)

    history = {
        "loss": [], "img_loss": [], "weights_sparsity": [], "palette_rep": []
    }
    n = len(gs_set)
    os.makedirs("palettes", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    scene = os.path.basename(os.path.normpath(args.path))

    t0 = time.time()
    for epoch in range(args.epochs):
        idxs = np.random.permutation(n)
        avg_loss = avg_img = avg_sp = avg_rep = 0.0

        for i in idxs:
            cam, image_gt = gs_set[i]

            image, image_diff, palette, weights = model(
                params["pws"], params["shs"], params["palette_raw"],
                params["alphas_raw"], params["scales_raw"], params["rots_raw"],
                cam,
            )

            img_loss = image_loss_pg(image, image_diff, image_gt,
                                     lambda_dssim=args.lambda_dssim)
            sp_loss  = weights_sparsity_loss_pg(weights)
            rep_loss = palette_repulsion_loss_pg(palette, min_dist=args.rep_min_dist)

            loss = (img_loss
                    + args.lambda_sp * sp_loss
                    + args.lambda_rep * rep_loss)

            loss.backward()

            model.update_density_info()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            model.update_pws_lr(optimizer)

            avg_loss += loss.item()
            avg_img  += img_loss.item()
            avg_sp   += sp_loss.item()
            avg_rep  += rep_loss.item()

        avg_loss /= n; avg_img /= n; avg_sp /= n; avg_rep /= n
        history["loss"].append(avg_loss)
        history["img_loss"].append(avg_img)
        history["weights_sparsity"].append(avg_sp)
        history["palette_rep"].append(avg_rep)

        print(f"epoch {epoch:4d}  loss {avg_loss:.4f}  "
              f"img {avg_img:.4f}  sp {avg_sp:.4f}  rep {avg_rep:.4f}  "
              f"N {params['pws'].shape[0]}")

        with torch.no_grad():
            swatch = np.clip(0, 255,
                             palette2swatch(palette.detach().cpu().numpy()) * 255.).astype(np.uint8)
            save_image_to_file(swatch, f"palettes/{epoch:04d}.png", clobber=True)

            # Densification schedule
            if 1 < epoch <= 60:
                if epoch % 5 == 0:
                    print("  densifying...")
                    model.update_gaussian_density(params, optimizer)
                if epoch % 15 == 0:
                    print("  resetting alpha...")
                    model.reset_alpha(params, optimizer)

            # Periodic checkpoint
            if epoch > 0 and epoch % args.save_every == 0:
                fn = f"data/{scene}-pg-epoch{epoch:04d}.npz"
                npz_path, mlp_path = save_pg_checkpoint(fn, params, model)
                print(f"  checkpoint -> {npz_path}")
                print(f"               {mlp_path}")

    elapsed = time.time() - t0
    h, rem = divmod(elapsed, 3600); m, s = divmod(rem, 60)
    print(f"\nTraining done in {int(h):02d}:{int(m):02d}:{int(s):02d}")

    # Final save
    final_fn = f"data/{scene}-pg.npz"
    npz_path, mlp_path = save_pg_checkpoint(final_fn, params, model)
    print(f"Final model -> {npz_path}")
    print(f"MLP weights -> {mlp_path}")

    # Final palette diagnostic
    with torch.no_grad():
        p = get_palette(params["palette_raw"]).cpu()
        print("\nFinal palette (RGB 0-255):")
        print((p * 255).round().int().numpy())
        print("Pairwise RGB distances (min should be >= rep_min_dist):")
        K = p.shape[0]
        min_d = float('inf')
        for i in range(K):
            for j in range(i + 1, K):
                d = torch.norm(p[i] - p[j]).item()
                min_d = min(min_d, d)
                print(f"  [{i}] vs [{j}]: {d:.4f}")
        print(f"Min pairwise distance: {min_d:.4f}  (target: >= {args.rep_min_dist})")

    # Loss curves
    plt.figure(figsize=(10, 6))
    plt.yscale('log')
    for k, v in history.items():
        plt.plot(v, label=k, linewidth=2)
    plt.xlabel("epoch"); plt.ylabel("loss (log)")
    plt.title(f"PaletteGaussian – {scene}")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"data/loss_curves_{scene}_pg.png", dpi=150)
    print(f"Loss curves -> data/loss_curves_{scene}_pg.png")


if __name__ == "__main__":
    main()