import torch
import numpy as np
import torch.optim as optim
import matplotlib.pyplot as plt
import time  
from gsplat.pytorch_ssim import *
from gsplat.gau_io import *
from gsplat.gausplat_dataset import *
from gsplat.utils import *
from gsplat.simplepalettes import *

import os

torch.autograd.set_detect_anomaly(True)

grey = torch.tensor([[128.0, 128.0]], device='cuda') / 255.

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)


if __name__ == "__main__":
    set_seed(104)
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", help="the path of dataset")
    parser.add_argument("--method", default="pg", choices=["pg", "rg"], help="pg=PaletteGaussian, rg=RecolorGaussian")
    parser.add_argument("--sh_order", type=int, default=3, help="order of spherical harmonics to use")
    parser.add_argument("--epochs", type=int, default=120, help="number of epochs for training")
    parser.add_argument("--resize_rate", type=float, default=1, help="resize rate of training images")
    parser.add_argument("--num_palette", type=int, default=5, help="number of palette to use")
    parser.add_argument("--num_bases", type=int, default=8, help="number of neural bases (rg only)")
    parser.add_argument("--use_white_bg", action='store_true', help="composite NeRF synthetic over white background")
    parser.add_argument("--AB_offsets_reg", type=float, default=0.1, help="AB offsets regularization")
    parser.add_argument("--weights_reg", type=float, default=0.0, help="weights sparsity regularization")
    args = parser.parse_args()

    # Import correct model based on method
    if args.method == "pg":
        from gsplat.gsmodel_pg import *
        if args.weights_reg == 0.0: # default
            weights_reg = 0.003
        else:
            weights_reg = args.weights_reg
    else:  # rg
        from gsplat.gsmodel_rg import *
        if args.weights_reg == 0.0: # default
            weights_reg = 0.2
        else:
            weights_reg = args.weights_reg

    if args.path:
        print("Try to training %s ..." % args.path)
        
        # Set lab_space based on method
        lab_space = (args.method == "rg")
        gs_set = GSplatDataset(args.path, resize_rate=args.resize_rate, lab_space=lab_space, use_white_bg=args.use_white_bg)
        
        print("==== Training Configuration ====")
        print(f"Method:                    {args.method}")
        print(f"Dataset path:              {args.path}")
        print(f"Weights sparsity:          {weights_reg}")
        print(f"SH order:                  {args.sh_order}")
        print(f"Number of epochs:          {args.epochs}")
        print(f"Number of palette colors:  {args.num_palette}")
        if args.method == "rg":
            print(f"Number of neural bases:    {args.num_bases}")
        print("================================")
    else:
        print("not path of dataset.")
        exit(0)

    # Get training params (different for pg vs rg)
    if args.method == "pg":
        training_params, adam_params = get_training_params(gs_set, args.sh_order, args.num_palette)
    else:  # rg
        training_params, adam_params, actual_palette_size = get_training_params(gs_set, args.sh_order, args.num_palette, args.num_bases)
        print(f"Actual palette size after merging: {actual_palette_size}")
    
    cam0, _ = gs_set[0]
    fig, ax = plt.subplots()
    img = ax.imshow(np.zeros(shape=(cam0.height, cam0.width, 3), dtype=np.uint8))
    txt = ax.text(50, 50, "", size=20, color='white')

    n = len(gs_set)
    
    # Create model (different for pg vs rg)
    if args.method == "pg":
        model = GSModel(gs_set.sence_size, len(gs_set) * args.epochs, num_palette=args.num_palette)
    else:  # rg
        model = GSModel(gs_set.sence_size, len(gs_set) * args.epochs, num_palette=actual_palette_size, num_bases=args.num_bases)
        # Add MLP parameters - starts at 0, activated at iter 7000
        adam_params.append({"params": model.neural_basis_mlp.parameters(), "lr": 0.0, "name": "mlp"})
    
    optimizer = optim.Adam(adam_params, lr=0.000, eps=1e-15)
    
    # track losses
    if args.method == "rg":
        history = {
            "loss": [],
            "img_loss": [],
            "weights_sparsity": [],
            "palette_reg": [],
            "offset_reg": []
        }
        palette_init = torch.sigmoid(training_params["palette_raw"]).detach().clone()
    else:
        history = {
            "loss": [],
            "img_loss": [],
            "weights_sparsity": []
        }

    # start timer
    start_time = time.time()

    for epoch in range(args.epochs):
        idxs = np.arange(n)
        np.random.shuffle(idxs)
        
        if args.method == "rg":
            avg_loss = avg_img_loss = avg_weights_sparsity = avg_palette_reg = avg_offset_reg = 0
        else:
            avg_loss = avg_img_loss = avg_weights_sparsity = 0

        for i in idxs:
            cam, image_gt = gs_set[i]

            # Get current tau (for rg, based on iteration)
            if args.method == "rg":
                tau = model.get_current_tau()
            
            image, image_diff, palette, weights, delta_L = model(*training_params.values(), cam)  
            
            # regularization
            if args.method == "pg":
                weights_sparsity = weights_sparsity_loss_pg(weights)
            else:  # rg
                weights_sparsity = weights_sparsity_loss_rg(weights, tau=tau)
            
            # reconstruction loss
            if args.method == "pg":
                img_loss = image_loss_pg(image, image_diff, image_gt)
                
                # final loss
                loss = img_loss + weights_reg * weights_sparsity 
            else:  # rg
                img_loss = image_loss_rg(image, image_gt)
                
                # Add regularizers for rg and track them separately
                palette_reg = palette_regularizer_rg(palette, palette_init)
                #img_loss = img_loss + palette_reg
                
                delta_A = training_params["delta_A_raw"]
                delta_B = training_params["delta_B_raw"]
                offset_reg = offset_regularizer_rg(delta_A, delta_B, lambda_AB_offset=args.AB_offsets_reg)
                #img_loss = img_loss + offset_reg
                
                avg_palette_reg += palette_reg.item()
                avg_offset_reg += offset_reg.item()
                
                # final loss
                loss = img_loss + weights_reg * weights_sparsity + palette_reg + offset_reg
                   
            loss.backward()
            
            model.update_density_info()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            model.update_pws_lr(optimizer)

            avg_loss += loss.item()  
            avg_img_loss += img_loss.item()   
            avg_weights_sparsity += weights_sparsity.item()
                
        avg_loss /= n
        avg_img_loss /= n
        avg_weights_sparsity /= n
        
        ######
        with torch.no_grad():
            if args.method == "rg" and model.iteration >= model.introduce_offsets_at_iter:
                delta_A_mean = training_params["delta_A_raw"].abs().mean().item()
                delta_B_mean = training_params["delta_B_raw"].abs().mean().item()
                
                # Compute ΔL
                view_dirs = training_params["pws"] - cam.twc
                view_dirs = view_dirs / (torch.norm(view_dirs, dim=1, keepdim=True) + 1e-8)
                neural_bases = model.neural_basis_mlp(view_dirs)
                delta_L = torch.einsum('nb,nbp->np', training_params["f_raw"], neural_bases)
                delta_L_mean = delta_L.abs().mean().item()
                
                print(f"  Offset magnitudes - ΔL: {delta_L_mean:.6f}, ΔA: {delta_A_mean:.6f}, ΔB: {delta_B_mean:.6f}")
        ######
        
        # save to history
        history["loss"].append(avg_loss)
        history["img_loss"].append(avg_img_loss)
        history["weights_sparsity"].append(avg_weights_sparsity)
        
        if args.method == "rg":
            avg_palette_reg /= n
            avg_offset_reg /= n
            history["palette_reg"].append(avg_palette_reg)
            history["offset_reg"].append(avg_offset_reg)
            
            print(
                "epoch:%d avg_loss:%.4f, img_loss:%.4f, weights_sparsity:%.4f, "
                "palette_reg:%.6f, offset_reg:%.6f, tau:%.3f, iter:%d"
                % (epoch, avg_loss, avg_img_loss, avg_weights_sparsity, 
                   avg_palette_reg, avg_offset_reg, tau, model.iteration)
            )
        else:
            print(
                "epoch:%d avg_loss:%.4f, img_loss:%.4f, weights_sparsity:%.4f"
                % (epoch, avg_loss, avg_img_loss, avg_weights_sparsity)
            )

        with torch.no_grad():
            # Save palette (convert LAB to RGB for rg)
            if args.method == "rg":
                # Convert LAB to RGB inline
                from skimage.color import lab2rgb
                L = palette[:, 0] * 100.0
                A = palette[:, 1] * 255.0 - 128.0
                B = palette[:, 2] * 255.0 - 128.0
                palette_lab = torch.stack([L, A, B], dim=-1).cpu().numpy()
                palette_rgb = lab2rgb(palette_lab.reshape(-1, 1, 3)).reshape(-1, 3)
                palette_img = np.clip(0, 255, palette2swatch(palette_rgb) * 255.).astype(np.uint8)
            else:  # pg
                palette_img = np.clip(0, 255, palette2swatch(palette.cpu().numpy()) * 255.).astype(np.uint8)
            save_image_to_file(palette_img, 'palettes/'+str(epoch)+'.png', clobber=True)
            
            #if (epoch > 1 and epoch <= 60):
            if 1 < epoch <= args.epochs // 2:
                if (epoch % 5 == 0):
                    print("updating gaussian density...")
                    model.update_gaussian_density(training_params, optimizer)
                if (epoch % 15 == 0):
                    print("reseting gaussian alpha...")
                    model.reset_alpha(training_params, optimizer)
            if (epoch % 25 == 0):
                fn = "data/epoch%04d.npz" % epoch
                if args.method == "rg":
                    save_training_params(fn, training_params, model, method=args.method)
                else:
                    save_training_params(fn, training_params, None, method=args.method)
                print("trained data is saved to %s" % fn)

    # stop timer
    end_time = time.time()
    elapsed = end_time - start_time
    h, rem = divmod(elapsed, 3600)
    m, s = divmod(rem, 60)
    print(f"Total training time: {int(h):02d}:{int(m):02d}:{int(s):02d} (hh:mm:ss)")
    
    # Extract scene name from path
    # Handle paths like "llff-dataset/fern" or "data/nerf_synthetic/lego"
    scene_name = os.path.basename(os.path.normpath(args.path))
    
    # Save final model with scene name
    final_fn = f"data/{scene_name}-{args.method}.npz"
    if args.method == "rg":
        save_training_params(final_fn, training_params, model, method=args.method)
    else:
        save_training_params(final_fn, training_params, None, method=args.method)
    print(f"Training is finished. Final model saved to {final_fn}")
    
    # save loss curves with scene name
    plt.figure(figsize=(10,6))
    plt.yscale('log')
    
    if args.method == "rg":
        # Plot main losses
        plt.plot(history["loss"], label="Total Loss", linewidth=2)
        plt.plot(history["img_loss"], label="Image Loss", linewidth=2)
        plt.plot(history["weights_sparsity"], label="Weights Sparsity", linewidth=2)
        plt.plot(history["palette_reg"], label="Palette Regularization", linewidth=2, linestyle='--')
        plt.plot(history["offset_reg"], label="Offset Regularization", linewidth=2, linestyle='--')
    else:
        plt.plot(history["loss"], label="Total Loss", linewidth=2)
        plt.plot(history["img_loss"], label="Image Loss", linewidth=2)
        plt.plot(history["weights_sparsity"], label="Weights Sparsity", linewidth=2)
        
    plt.xlabel("Epochs")
    plt.ylabel("Loss (log scale)")
    plt.legend()
    plt.title(f"Training Losses - {scene_name} ({args.method.upper()})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save loss curves with scene name
    loss_curve_fn = f"data/loss_curves_{scene_name}_{args.method}.png"
    plt.savefig(loss_curve_fn, dpi=150)
    print(f"Loss curves saved to {loss_curve_fn}")