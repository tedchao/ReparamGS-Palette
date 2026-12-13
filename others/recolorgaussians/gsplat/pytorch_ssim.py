"""
this file is modified from pytorch-ssim
https://github.com/Po-Hsun-Su/pytorch-ssim/blob/master/pytorch_ssim/__init__.py
"""
import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp
from gsplat.utils import *

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(
        _1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(
        channel, 1, window_size, window_size).contiguous())
    return window


def _ssim(img1, img2, window, window_size, channel, range_, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1*mu2

    sigma1_sq = F.conv2d(
        img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(
        img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size //
                       2, groups=channel) - mu1_mu2

    C1 = (0.01 * range_)**2
    C2 = (0.03 * range_)**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / \
        ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def ssim(img1, img2, range_=1, window_size=11, size_average=True):
    channel = img1.shape[-3]
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, range_, size_average)


############## PaletteGaussian (pg) loss functions ##############

def weights_sparsity_loss_pg(weights, eps=1e-8):
    """
    Sparsity loss based on effective number of active palette colors.
    Encourages one-hot palette weights per Gaussian.
    [Aksoy et al. 2017] Unmixing-Based Soft Color Segmentation for Image Manipulation.
    
    Args:
        weights: (N, P) tensor where N is number of Gaussians, P is palette size
        eps: small constant for numerical stability
        
    Returns:
        scalar loss
    """
    # For each Gaussian (row), compute sparsity metric
    # L_sp = (sum of weights) / (sum of weights^2) - 1
    
    s1 = weights.sum(dim=1)  # (N,) - sum across palette dimension
    s2 = (weights ** 2).sum(dim=1) + eps  # (N,) - sum of squares
    
    sparsity_per_gaussian = (s1 / s2) - 1.0  # (N,)
    
    return sparsity_per_gaussian.mean()


def image_loss_pg(image, image_diff, gt_image, loss_lambda=0.2):
    """
    Combined image reconstruction loss for PaletteGaussian.
    L_color from equation (12): ||C_gt - C_render||² + ||C_gt - C_d||²
    Plus D-SSIM term.
    
    Args:
        image: rendered full image (C, H, W)
        image_diff: rendered diffuse/palette component (C, H, W)
        gt_image: ground truth image (C, H, W)
        loss_lambda: weight for D-SSIM term (default 0.2)
        
    Returns:
        scalar loss
    """
    # L_color: reconstruction loss on both full and diffuse images
    image_loss_render = (torch.norm(image - gt_image, dim=0)**2).mean()
    image_loss_diff = (torch.norm(image_diff - gt_image, dim=0)**2).mean()
    
    L_color = image_loss_render + image_loss_diff
    
    # D-SSIM term (1 - SSIM)
    loss_dssim = 1.0 - ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
    
    # Combined loss (sparsity handled separately in training loop)
    return (1.0 - loss_lambda) * L_color + loss_lambda * loss_dssim


############## RecolorGaussian (rg) loss functions ##############

def weights_sparsity_loss_rg(weights, tau=1.0):
    """
    Smooth L0 approximation for sparsity as described in RecolorGaussian paper.
    Uses decreasing temperature schedule during training.
    
    L_sp = m - sum(h_tau(w_i))
    where h_tau(x) = exp(-x^2 / (2*tau^2))
    
    Args:
        weights: (N, P) tensor where N is number of Gaussians, P is palette size
        tau: temperature parameter (decreases during training)
        
    Returns:
        scalar loss
    """
    num_palette = weights.shape[1]
    
    # Compute smooth indicator function h_tau(w)
    h_tau = torch.exp(-weights ** 2 / (2 * tau ** 2))
    
    # L_sp = m - sum(h_tau(w_i))
    # Higher value means more sparse (fewer active palette colors)
    sparsity = (num_palette - h_tau.sum(dim=1)).mean()
    
    return sparsity


def palette_regularizer_rg(palette_current, palette_init, lambda_palette=0.01):
    """
    Palette regularization loss to keep palette close to initialization.
    Equation (12) in RecolorGaussian paper: L_palette = λ * ||P - P_init||²
    
    Args:
      palette_current: current palette (num_palette, 3) in LAB space
      palette_init: initial palette (num_palette, 3) in LAB space
      lambda_palette: regularization weight (default 0.01)
      
    Returns:
      scalar loss
    """
    # Squared L2 norm: ||P - P_init||² = sum((P - P_init)²)
    return lambda_palette * ((palette_current - palette_init) ** 2).sum()


def offset_regularizer_rg(delta_A, delta_B, lambda_L_offset=0.0, lambda_AB_offset=0.1):
    """
    Offset regularization: L_offset = λ * ||ΔA + ΔB||²
    """
    return lambda_AB_offset * ((delta_A + delta_B) ** 2).mean()# + lambda_L_offset * (delta_L ** 2).mean()
    #return lambda_offset * ((delta_A + delta_B) ** 2).sum()


def image_loss_rg(image, gt_image, lambda_ssim=0.2):
    """
    Image reconstruction loss for RecolorGaussian.
    Combines L1 loss with SSIM loss as in 3D Gaussian Splatting paper.
    Equation (11) in RecolorGaussian paper.
    
    Args:
        image: rendered image (C, H, W) in LAB space
        gt_image: ground truth image (C, H, W) in LAB space
        lambda_ssim: weight for SSIM term (default 0.2)
        
    Returns:
        scalar loss
    """
    # L1 loss
    l1_loss = F.l1_loss(image, gt_image)
    
    # SSIM loss (1 - SSIM)
    ssim_loss = 1.0 - ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
    
    # Combined loss
    return (1.0 - lambda_ssim) * l1_loss + lambda_ssim * ssim_loss


def total_loss_rg(image, image_diff, gt_image, weights, 
                  palette_current, palette_init,
                  delta_A, delta_B,
                  tau=1.0,
                  lambda_ssim=0.2, 
                  lambda_palette=0.01, 
                  lambda_offset=0.1, 
                  lambda_sp=0.2):
    """
    Total loss for RecolorGaussian as described in paper.
    Equation (18): L = L_image + λ_palette*L_palette + λ_offset*L_offset + λ_sp*L_sp
    
    Args:
        image: rendered full image (C, H, W) in LAB space
        image_diff: rendered diffuse image (C, H, W) - not used in final loss but kept for compatibility
        gt_image: ground truth image (C, H, W) in LAB space
        weights: palette weights (N, num_palette)
        palette_current: current palette (num_palette, 3)
        palette_init: initial palette (num_palette, 3)
        delta_A: chromaticity offset A (N, num_palette)
        delta_B: chromaticity offset B (N, num_palette)
        tau: temperature for sparsity loss
        lambda_ssim: weight for SSIM in image loss (default 0.2)
        lambda_palette: weight for palette regularization (default 0.01)
        lambda_offset: weight for offset regularization (default 0.1)
        lambda_sp: weight for sparsity loss (default 0.2)
        
    Returns:
        scalar total loss
    """
    # Image reconstruction loss
    loss_image = image_loss_rg(image, gt_image, lambda_ssim=lambda_ssim)
    
    # Palette regularization
    loss_palette = palette_regularizer_rg(palette_current, palette_init, lambda_palette=lambda_palette)
    
    # Offset regularization
    loss_offset = offset_regularizer_rg(delta_A, delta_B, lambda_offset=lambda_offset)
    
    # Sparsity loss
    loss_sp = weights_sparsity_loss_rg(weights, tau=tau)
    
    # Total loss
    total = loss_image + loss_palette + loss_offset + lambda_sp * loss_sp
    
    return total


if __name__ == "__main__":
    height, width = 100, 100
    num_gaussians = 1000
    num_palette = 5
    
    # Test PaletteGaussian losses
    print("Testing PaletteGaussian (pg) losses:")
    image_pg = torch.rand([3, height, width], dtype=torch.float32).to('cuda')
    image_diff_pg = torch.rand([3, height, width], dtype=torch.float32).to('cuda')
    image_gt_pg = torch.rand([3, height, width], dtype=torch.float32).to('cuda')
    weights_pg = torch.rand([num_gaussians, num_palette], dtype=torch.float32).to('cuda')
    weights_pg = weights_pg / weights_pg.sum(dim=1, keepdim=True)  # Normalize
    
    loss_img_pg = image_loss_pg(image_pg, image_diff_pg, image_gt_pg)
    loss_sp_pg = weights_sparsity_loss_pg(weights_pg)
    print(f"PG Image Loss: {loss_img_pg.item():.4f}")
    print(f"PG Sparsity Loss: {loss_sp_pg.item():.4f}")
    
    # Test RecolorGaussian losses
    print("\nTesting RecolorGaussian (rg) losses:")
    image_rg = torch.rand([3, height, width], dtype=torch.float32).to('cuda')
    image_gt_rg = torch.rand([3, height, width], dtype=torch.float32).to('cuda')
    weights_rg = torch.rand([num_gaussians, num_palette], dtype=torch.float32).to('cuda')
    palette_current = torch.rand([num_palette, 3], dtype=torch.float32).to('cuda')
    palette_init = torch.rand([num_palette, 3], dtype=torch.float32).to('cuda')
    delta_A = torch.randn([num_gaussians, num_palette], dtype=torch.float32).to('cuda') * 0.1
    delta_B = torch.randn([num_gaussians, num_palette], dtype=torch.float32).to('cuda') * 0.1
    
    loss_img_rg = image_loss_rg(image_rg, image_gt_rg)
    loss_sp_rg = weights_sparsity_loss_rg(weights_rg, tau=1.0)
    loss_pal_rg = palette_regularizer_rg(palette_current, palette_init)
    loss_off_rg = offset_regularizer_rg(delta_A, delta_B)
    
    print(f"RG Image Loss: {loss_img_rg.item():.4f}")
    print(f"RG Sparsity Loss: {loss_sp_rg.item():.4f}")
    print(f"RG Palette Regularizer: {loss_pal_rg.item():.4f}")
    print(f"RG Offset Regularizer: {loss_off_rg.item():.4f}")
    
    # Test total loss
    loss_total_rg = total_loss_rg(
        image_rg, image_rg, image_gt_rg, weights_rg,
        palette_current, palette_init, delta_A, delta_B
    )
    print(f"RG Total Loss: {loss_total_rg.item():.4f}")