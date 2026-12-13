from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Tuple
from gsplat.read_write_model import *
from PIL import Image
import torch
import torchvision
from plyfile import PlyData
import torchvision.transforms as transforms
import json

import numpy as np
from skimage.color import rgb2lab

    
def normalize_lab(lab_image):
    """
    Normalize Lab image to [0, 1] range.
    Input: lab_image (H, W, 3) in standard Lab range
    Output: normalized (H, W, 3) in [0, 1]
    """
    L = lab_image[..., 0] / 100.0
    a = (lab_image[..., 1] + 128.0) / 255.0
    b = (lab_image[..., 2] + 128.0) / 255.0
    return np.stack([L, a, b], axis=-1)

class Camera:
    def __init__(self, id, width, height, fx, fy, cx, cy, Rcw, tcw, path):
        self.id = id
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.Rcw = Rcw
        self.tcw = tcw
        self.twc = -torch.linalg.inv(Rcw) @ tcw
        self.path = path

### Use Lab-space
class GSplatDataset(Dataset):
    def __init__(self, path, resize_rate=1, device='cuda', lab_space=False, 
                 use_white_bg=False, random_init=False, split='train', 
                 test_every=8, dataset_type='auto') -> None:
        """
        Args:
            path: Dataset path
            resize_rate: Image resize factor
            device: Device for tensors
            lab_space: If True, convert images to Lab space
            use_white_bg: If True, composite RGBA images over white background (for NeRF synthetic)
            random_init: If True, use random initialization instead of COLMAP points
            split: 'train', 'test', 'val', or 'all' (default: 'train')
            test_every: Use every Nth image for testing (default: 8, following NeRF/3DGS)
            dataset_type: 'auto', 'colmap', or 'blender'
                - 'auto': Auto-detect based on directory structure
                - 'colmap': Load from sparse/0 (real scenes)
                - 'blender': Load from transforms_*.json (NeRF synthetic)
        """
        super().__init__()
        self.device = device
        self.resize_rate = resize_rate
        self.use_white_bg = use_white_bg
        self.random_init = random_init
        self.lab_space = lab_space
        self.split = split
        self.test_every = test_every
        
        # Auto-detect dataset type
        if dataset_type == 'auto':
            if (Path(path) / 'transforms_train.json').exists():
                dataset_type = 'blender'
            elif (Path(path) / 'sparse' / '0').exists():
                dataset_type = 'colmap'
            else:
                raise ValueError(f"Cannot auto-detect dataset type for {path}")
        
        print(f"Dataset type: {dataset_type}")
        
        # Load based on type
        if dataset_type == 'blender':
            self._load_blender(path, split)
        elif dataset_type == 'colmap':
            self._load_colmap(path, split, test_every)
        else:
            raise ValueError(f"Invalid dataset_type: {dataset_type}")

    def _load_blender(self, path, split):
        """Load NeRF Synthetic dataset from transforms.json"""
        # Determine which transform file to load
        if split == 'train':
            transform_file = 'transforms_train.json'
        elif split == 'test':
            transform_file = 'transforms_test.json'
        elif split == 'val':
            transform_file = 'transforms_val.json'
        else:
            raise ValueError(f"Invalid split for blender: {split}. Use 'train', 'test', or 'val'")
        
        transform_path = Path(path) / transform_file
        if not transform_path.exists():
            raise FileNotFoundError(f"Transform file not found: {transform_path}")
        
        with open(transform_path, 'r') as f:
            meta = json.load(f)
        
        self.cameras = []
        self.images = []
        self.masks = [] if self.use_white_bg else None
        
        # Camera intrinsics (same for all frames in Blender)
        camera_angle_x = meta['camera_angle_x']
        
        print(f"\nLoading Blender dataset:")
        print(f"  Path: {path}")
        print(f"  Split: {split}")
        print(f"  Transform file: {transform_file}")
        
        for idx, frame in enumerate(meta['frames']):
            # Image path
            file_path = frame['file_path']
            # Handle both with and without extension
            if not file_path.endswith('.png'):
                file_path += '.png'
            
            # Try different possible locations
            possible_paths = [
                Path(path) / file_path,
                Path(path) / file_path.replace('./', ''),
                Path(path) / Path(file_path).name,
            ]
            
            im_path = None
            for p in possible_paths:
                if p.exists():
                    im_path = p
                    break
            
            if im_path is None:
                raise FileNotFoundError(f"Image not found. Tried: {possible_paths}")
            
            # Load image (always RGBA for Blender synthetic)
            image_pil = Image.open(im_path).convert('RGBA')
            
            if self.resize_rate != 1:
                new_size = (int(image_pil.width * self.resize_rate), 
                           int(image_pil.height * self.resize_rate))
                image_pil = image_pil.resize(new_size, Image.LANCZOS)
            
            # Process image
            image_np = np.asarray(image_pil).astype(np.float32) / 255.0
            rgb = image_np[..., :3]
            alpha = image_np[..., 3:4]
            
            if self.use_white_bg:
                # Composite over white background
                white = np.array([1.0, 1.0, 1.0])
                image_np = rgb * alpha + white * (1 - alpha)
                
                mask = torch.from_numpy(alpha.squeeze()).to(self.device).to(torch.float32)
                self.masks.append(mask)
                
                if idx == 0:
                    print(f"  Using white background compositing + masked grey penalty")
                    print(f"  Object pixels (alpha > 0.5): {(alpha > 0.5).sum() / alpha.size * 100:.1f}%")
            else:
                # Just use RGB (ignore alpha)
                image_np = rgb
            
            # Convert to Lab if requested
            if self.lab_space:
                image_np = normalize_lab(rgb2lab(image_np))
            
            image = torch.from_numpy(image_np).permute(2, 0, 1).to(self.device).to(torch.float32)
            
            # Camera parameters
            width = image_pil.width
            height = image_pil.height
            
            # Focal length from field of view
            focal = 0.5 * width / np.tan(0.5 * camera_angle_x)
            fx = fy = focal
            cx = width / 2.0
            cy = height / 2.0
            
            # Camera pose (c2w format in Blender)
            c2w = np.array(frame['transform_matrix'], dtype=np.float32)
            
            # Blender to OpenGL coordinate system
            # Blender: +Y up, +Z back, +X right
            # OpenGL/COLMAP: +Y up, -Z forward, +X right
            c2w[:, 1:3] *= -1  # Flip Y and Z axes
            
            # Convert c2w to w2c (camera to world -> world to camera)
            w2c = np.linalg.inv(c2w)
            Rcw = torch.from_numpy(w2c[:3, :3]).to(self.device).to(torch.float32)
            tcw = torch.from_numpy(w2c[:3, 3]).to(self.device).to(torch.float32)
            
            camera = Camera(idx, width, height, fx, fy, cx, cy, Rcw, tcw, str(im_path))
            
            self.cameras.append(camera)
            self.images.append(image)
        
        print(f"  Images loaded: {len(self.cameras)}")
        print(f"  Resolution: {width}x{height}")
        print(f"  Focal length: {focal:.2f}")
        
        # Compute scene size
        twcs = torch.stack([cam.twc for cam in self.cameras])
        cam_dist = torch.linalg.norm(twcs - torch.mean(twcs, axis=0), axis=1)
        self.sence_size = float(torch.max(cam_dist)) * 1.1
        
        # Initialize points (only for training)
        if split == 'train':
            if self.random_init:
                print("  Using random initialization (100K points)")
                self.gs = self._random_initialization(num_points=100000)
            else:
                print("  Warning: Blender dataset has no COLMAP points, using random init")
                self.gs = self._random_initialization(num_points=100000)
        else:
            self.gs = None

    def _load_colmap(self, path, split, test_every):
        """Load COLMAP dataset from sparse/0"""
        camera_params, image_params = read_model(Path(path, "sparse/0"), ext='.bin')
        
        all_cameras = []
        all_images = []
        all_masks = [] if self.use_white_bg else None
        
        # Load all images first
        for idx, image_param in enumerate(image_params.values()):
            i = image_param.camera_id
            camera_param = camera_params[i]
            
            im_path = str(Path(path, "images", image_param.name))
            
            # Load with or without alpha
            if self.use_white_bg:
                image_pil = Image.open(im_path).convert('RGBA')
            else:
                image_pil = Image.open(im_path).convert('RGB')
            
            if self.resize_rate != 1:
                new_size = (int(image_pil.width * self.resize_rate), 
                           int(image_pil.height * self.resize_rate))
                image_pil = image_pil.resize(new_size, Image.LANCZOS)
            
            # Convert to numpy
            image_np = np.asarray(image_pil).astype(np.float32) / 255.0
            
            if self.use_white_bg:
                # Split RGB and alpha
                rgb = image_np[..., :3]
                alpha = image_np[..., 3:4]
                
                # Composite over white background
                white = np.array([1.0, 1.0, 1.0])
                image_np = rgb * alpha + white * (1 - alpha)
                
                mask = torch.from_numpy(alpha.squeeze()).to(self.device).to(torch.float32)
                all_masks.append(mask)
                
                if idx == 0:
                    print(f"Using white background compositing + masked grey penalty")
                    print(f"  Object pixels (alpha > 0.5): {(alpha > 0.5).sum() / alpha.size * 100:.1f}%")
            
            # Convert to normalized Lab if requested
            if self.lab_space:
                image_np = normalize_lab(rgb2lab(image_np))

            # Use original (resized) image size for scale
            w_scale = image_pil.width / camera_param.width
            h_scale = image_pil.height / camera_param.height
            
            fx = camera_param.params[0] * w_scale
            fy = camera_param.params[1] * h_scale
            cx = camera_param.params[2] * w_scale
            cy = camera_param.params[3] * h_scale
            
            # Build camera
            Rcw = torch.from_numpy(image_param.qvec2rotmat()).to(self.device).to(torch.float32)
            tcw = torch.from_numpy(image_param.tvec).to(self.device).to(torch.float32)
            camera = Camera(image_param.id, image_pil.width, image_pil.height, 
                          fx, fy, cx, cy, Rcw, tcw, im_path)
            
            # Convert to torch tensor (C, H, W)
            image = torch.from_numpy(image_np).permute(2, 0, 1).to(self.device).to(torch.float32)
            
            all_cameras.append(camera)
            all_images.append(image)
        
        # Apply train/test split
        total_images = len(all_cameras)
        
        if split == 'train':
            indices = [i for i in range(total_images) if i % test_every != 0]
        elif split == 'test':
            indices = [i for i in range(total_images) if i % test_every == 0]
        elif split == 'all':
            indices = list(range(total_images))
        else:
            raise ValueError(f"Invalid split: {split}. Must be 'train', 'test', or 'all'")
        
        # Filter cameras/images based on split
        self.cameras = [all_cameras[i] for i in indices]
        self.images = [all_images[i] for i in indices]
        if self.use_white_bg:
            self.masks = [all_masks[i] for i in indices]
        else:
            self.masks = None
        
        print(f"\n{'='*60}")
        print(f"Dataset: {path}")
        print(f"Total images: {total_images}")
        print(f"Split: {split}")
        print(f"Selected images: {len(indices)}")
        if split in ['train', 'test']:
            print(f"Test every: {test_every}")
            print(f"Indices: {indices[:10]}{'...' if len(indices) > 10 else ''}")
        print(f"{'='*60}\n")
        
        # Compute scene size from ALL cameras
        all_twcs = torch.stack([cam.twc for cam in all_cameras])
        cam_dist = torch.linalg.norm(all_twcs - torch.mean(all_twcs, axis=0), axis=1)
        self.sence_size = float(torch.max(cam_dist)) * 1.1
        
        # Load or create initial points (only needed for training)
        if split == 'train':
            if self.random_init:
                print("Using random initialization (100K points)")
                self.gs = self._random_initialization(num_points=100000, all_cameras=all_cameras)
            else:
                try:
                    self.gs = np.load(Path(path, "sparse/0/points3D.npy"))
                    print(f"Loaded {len(self.gs['pw'])} COLMAP points")
                except:
                    self.gs = read_points_bin_as_gau(Path(path, "sparse/0/points3D.bin"))
                    np.save(Path(path, "sparse/0/points3D.npy"), self.gs)
                    print(f"Loaded {len(self.gs['pw'])} COLMAP points")
        else:
            self.gs = None

    def _random_initialization(self, num_points=100000, all_cameras=None):
        """Generate random point cloud (positions only, SH params done in gsmodel.py)"""
        if all_cameras is None:
            all_cameras = self.cameras
            
        camera_positions = torch.stack([cam.twc for cam in all_cameras])
        scene_center = camera_positions.mean(dim=0).cpu().numpy()
        scene_radius = torch.norm(camera_positions - camera_positions.mean(dim=0), dim=1).max().item()
        
        # Generate random points uniformly inside bounding volume
        points = np.random.uniform(-1, 1, (num_points, 3)).astype(np.float32)
        points = points * scene_radius + scene_center
        
        # Dummy values for other fields (will be overwritten by get_training_params)
        dummy_sh = np.zeros((num_points, 48), dtype=np.float32)
        dummy_scale = np.ones((num_points, 3), dtype=np.float32) * (scene_radius * 0.01)
        dummy_rot = np.zeros((num_points, 4), dtype=np.float32)
        dummy_rot[:, 0] = 1.0
        dummy_alpha = np.ones((num_points,), dtype=np.float32)  # Shape: (num_points,)
        
        return {
            'pw': points,
            'sh': dummy_sh,
            'scale': dummy_scale,
            'rot': dummy_rot,
            'alpha': dummy_alpha
        }

    def __getitem__(self, index: int):
        return self.cameras[index], self.images[index]

    def __len__(self) -> int:
        return len(self.images)


if __name__ == "__main__":
    # Example 1: COLMAP dataset
    print("="*60)
    print("COLMAP Dataset Example")
    print("="*60)
    path_colmap = '/home/liu/bag/gaussian-splatting/tandt/train'
    
    train_set = GSplatDataset(path_colmap, lab_space=True, split='train', test_every=8)
    print(f"Train images: {len(train_set)}\n")
    
    test_set = GSplatDataset(path_colmap, lab_space=True, split='test', test_every=8)
    print(f"Test images: {len(test_set)}\n")
    
    # Example 2: Blender dataset (auto-detect)
    print("="*60)
    print("Blender Dataset Example (auto-detect)")
    print("="*60)
    path_blender = 'data/nerf_synthetic/lego'
    
    train_set_blender = GSplatDataset(path_blender, lab_space=True, use_white_bg=True, 
                                      random_init=True, split='train')
    print(f"Train images: {len(train_set_blender)}\n")
    
    test_set_blender = GSplatDataset(path_blender, lab_space=True, 
                                     use_white_bg=True, split='test')
    print(f"Test images: {len(test_set_blender)}\n")