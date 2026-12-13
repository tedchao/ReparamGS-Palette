import torch
import numpy as np
import itertools
import sys
import os

from torchvision.utils import save_image
from PIL import Image

# we need to use 'ConvexHull' function from this package
from scipy.spatial import ConvexHull

# import algorithm-related function from files
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
from sh_convexhull.simplify_convexhull import *

from skimage.color import rgb2lab

def rgb_to_normalized_lab(rgb_array):
    """
    Convert (6, 3) RGB array in [0, 1] to normalized Lab in [0, 1]
    """
    # Reshape for rgb2lab (treat each row as a 1x1 image)
    rgb_pixels = rgb_array.reshape((6, 1, 1, 3))
    
    # Convert to Lab (range: L ∈ [0,100], a/b ∈ ~[-128,127])
    lab_pixels = rgb2lab(rgb_pixels).reshape((6, 3))
    
    # Normalize each channel
    L = lab_pixels[:, 0] / 100.0
    a = (lab_pixels[:, 1] + 128.0) / 255.0
    b = (lab_pixels[:, 2] + 128.0) / 255.0
    
    # Stack into normalized Lab
    lab_normalized = np.stack([L, a, b], axis=1)
    return lab_normalized

def denormalize_lab(image_lab):
    """
    image_lab: torch.Tensor (3, H, W) with values in [0, 1]
    Returns: torch.Tensor (3, H, W), Lab in original scale
    """
    L = image_lab[0:1] * 100.0
    a = image_lab[1:2] * 255.0 - 128.0
    b = image_lab[2:3] * 255.0 - 128.0
    return torch.cat([L, a, b], dim=0)




### For initialization of palette SH
# 1. Find three anchor views
# 2. Compute RGB palette on rgbs from these three views
# 3. Convert RGB palette to SH palette via least squares

# Viewing direction = -R[:, 2]
def get_view_directions(dataset):
    # Rcw is world → camera, so forward = -Rcw[:, 2]
    rot_matrices = torch.stack([cam.Rcw for cam in dataset.cameras])  # (N, 3, 3)
    view_dirs = -rot_matrices[:, :, 2]  # (N, 3)
    return view_dirs

def select_3_anchor_views(view_dirs):
    print('Find anchor views...')
    
    view0 = 0
    dir0 = view_dirs[view0]

    # Step 1: find the second view that is farthest from view0
    angles = torch.acos(torch.clamp(view_dirs @ dir0, -1.0, 1.0))  # (N,)
    view1 = torch.argmax(angles).item()
    dir1 = view_dirs[view1]

    # Step 2: for third view, maximize min angle to both view0 and view1
    min_angles = torch.min(
        torch.stack([
            torch.acos(torch.clamp(view_dirs @ dir0, -1.0, 1.0)),
            torch.acos(torch.clamp(view_dirs @ dir1, -1.0, 1.0))
        ]), dim=0 ).values

    view2 = torch.argmax(min_angles).item()
    print('Anchor views found.')
    return [view0, view1, view2]

def flatten_images_to_rgb_array(images):
    # List to store each image's pixels as (H*W, 3)
    all_pixels = []
    
    for img in images:
        img = img.permute(1, 2, 0)  # (H, W, 3)
        pixels = img.reshape(-1, 3)  # (H*W, 3)
        all_pixels.append(pixels)
        
    # Concatenate all into one array: (N, 3)
    rgb_array = torch.cat(all_pixels, dim=0)  # (N, 3)
    
    return rgb_array.cpu().numpy()

def get_initial_palette(dataset, anchor_views, palette_size=6, save=True):
    print('Compute initial palette SH...')
    anchor_images = [dataset.images[i] for i in anchor_views]
    
    # option for saving anchor views
    if save:
        for i, img in enumerate(anchor_images):
            save_image(img.clamp(0, 1), f"anchor_image_{i}.png")
        print('Anchor views saved.')
    
    # find palette colors from anchor views
    rgb_np = flatten_images_to_rgb_array(anchor_images)  # shape (N, 3)
    og_hull = ConvexHull( rgb_np )	# compute Convex Hull ( not simplified )
    hvertices, hfaces = get_faces_vertices( og_hull )	# get all faces and vertices of the convex hull
    
    # get simplified convexhull (clipped already)
    palette = simplified_convex_hull( palette_size, hvertices, hfaces ).vs
    
    return torch.from_numpy(palette).type(torch.float32).to('cuda')
