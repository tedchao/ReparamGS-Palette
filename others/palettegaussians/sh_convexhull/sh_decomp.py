import sys
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)
from gsplat.gausplat import *
#from gsplat.gau_io import *
from gsplat.gau_io_sh import *
from gsplat.sh_coef import *

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../viewer'))
sys.path.append(parent_dir)
from viewer import *
from custom_items import *

import numpy as np
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA

import torch

device = 'cpu'

def rotation_matrix_from_axis_angle(axis, angle):
        c = np.cos(angle)
        s = np.sin(angle)
        t = 1 - c
        x, y, z = axis / np.linalg.norm(axis)
        rotation_matrix = np.array([
            [t*x*x + c, t*x*y - s*z, t*x*z + s*y, 0],
            [t*x*y + s*z, t*y*y + c, t*y*z - s*x, 0],
            [t*x*z - s*y, t*y*z + s*x, t*z*z + c, 0],
            [0, 0, 0, 1]
        ])
        return rotation_matrix


def create_rotation_matrix(angle):
        axis = np.array([0, 0, 1])
        rotation_matrix = rotation_matrix_from_axis_angle(axis, angle)
        return rotation_matrix
    
    
def rotate(sphere, angle_increment=0.01):
    rotation_angle = 0
    
    def updateTransform():
        nonlocal rotation_angle
        while True:
            T = create_rotation_matrix(rotation_angle)
            for i, s in enumerate(sphere.values()):
                T[0, 3] = 2.5 * i
                s.setTransform(T)
            rotation_angle += angle_increment
            time.sleep(0.02)  # Adjust the sleep duration as needed
            
    rotation_thread = threading.Thread(target=updateTransform)
    rotation_thread.daemon = True
    rotation_thread.start()

########
def simple_gamut_loss(sh, L=3):
    rowsum = np.sum(sh, axis=1, keepdims=True)
    bound1 = 0.25 * rowsum
    bound0 = 0.01 * rowsum
    violation1 = np.maximum(bound1 - 1, 0)
    violation0 = np.maximum(-bound0, 0)
    #print(0.5*violation1 + 0.5*violation0)
    #print(violation1)
    #print(violation0)
    return 0.5*np.mean(violation1) + 0.5*np.mean(violation0)

def palette_sh_gamut_loss(low_palette_shs, high_palette_shs, L=3):
    # Reconstruct palette SH
    sh_coeffs = np.concatenate((low_palette_shs, high_palette_shs), axis=1)  # shape: (palette_size, 48)
    
    ps, D = sh_coeffs.shape
    assert D == 3 * (L + 1)**2, "Expected 3 color channels with (L+1)^2 SH coeffs each"
    
    # Reshape to (palette_size, 3, 16)
    sh_reshaped = sh_coeffs.reshape(ps, (L + 1)**2, 3).transpose(0, 2, 1)
    
    # Split R, G, B
    sh_r = sh_reshaped[:, 0, :]  # shape (palette_size, 16)
    sh_g = sh_reshaped[:, 1, :]
    sh_b = sh_reshaped[:, 2, :]
    
    # Compute loss
    loss_r = simple_gamut_loss(sh_r, L)
    loss_g = simple_gamut_loss(sh_g, L)
    loss_b = simple_gamut_loss(sh_b, L)
    
    return (loss_r + loss_g + loss_b) / 3


def sh2color(sh, ray_dir, dim=108):
    #print(sh)
    # lib = np if mode == 'torch' else torch
    dCdSH = None
    if isinstance(sh, np.ndarray):
        dCdSH = np.zeros([sh.shape[0], ray_dir.shape[0]], dtype=np.float32)
    elif isinstance(sh, torch.Tensor):
        dCdSH = torch.zeros([sh.shape[0], ray_dir.shape[0]], dtype=torch.float32, device=device)
    else:
        raise TypeError("unsupport type.")
    
    sh_dim = np.min([sh.shape[0] * sh.shape[1], dim])
    dCdSH[0] = SH_C0_0
    color = dCdSH[0] * sh[0][:, np.newaxis]# + 0.5
    
    if (sh_dim <= 3):
        return color, dCdSH.T
    
    x = ray_dir[:, 0]
    y = ray_dir[:, 1]
    z = ray_dir[:, 2]
    dCdSH[1] = SH_C1_0 * y
    dCdSH[2] = SH_C1_1 * z
    dCdSH[3] = SH_C1_2 * x 
    
    color = color + \
        dCdSH[1] * sh[1][:, np.newaxis] + \
        dCdSH[2] * sh[2][:, np.newaxis] + \
        dCdSH[3] * sh[3][:, np.newaxis]
    
    if (sh_dim <= 12):
        return color, dCdSH.T
    x2 = x * x
    y2 = y * y
    z2 = z * z
    xy = x * y
    yz = y * z
    xz = x * z
    dCdSH[4] = SH_C2_0 * xy 
    dCdSH[5] = SH_C2_1 * yz 
    dCdSH[6] = SH_C2_2 * (2.0 * z2 - x2 - y2) 
    dCdSH[7] = SH_C2_3 * xz 
    dCdSH[8] = SH_C2_4 * (x2 - y2)
    
    
    color = color + \
        dCdSH[4] * sh[4][:, np.newaxis] + \
        dCdSH[5] * sh[5][:, np.newaxis] + \
        dCdSH[6] * sh[6][:, np.newaxis] + \
        dCdSH[7] * sh[7][:, np.newaxis] + \
        dCdSH[8] * sh[8][:, np.newaxis]
    
    if (sh_dim <= 27):
        return color, dCdSH.T
    dCdSH[9] = SH_C3_0 * y * (3.0 * x2 - y2) 
    dCdSH[10] = SH_C3_1 * xy * z 
    dCdSH[11] = SH_C3_2 * y * (4.0 * z2 - x2 - y2)
    dCdSH[12] = SH_C3_3 * z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2)
    dCdSH[13] = SH_C3_4 * x * (4.0 * z2 - x2 - y2)
    dCdSH[14] = SH_C3_5 * z * (x2 - y2)
    dCdSH[15] = SH_C3_6 * x * (x2 - 3.0 * y2)

    color = color +  \
        dCdSH[9] * sh[9][:, np.newaxis] + \
        dCdSH[10] * sh[10][:, np.newaxis] + \
        dCdSH[11] * sh[11][:, np.newaxis] + \
        dCdSH[12] * sh[12][:, np.newaxis] + \
        dCdSH[13] * sh[13][:, np.newaxis] + \
        dCdSH[14] * sh[14][:, np.newaxis] + \
        dCdSH[15] * sh[15][:, np.newaxis]
    
    if (sh_dim <= 48):
        return color, dCdSH.T
    
    x4 = x2 * x2
    y4 = y2 * y2
    z4 = z2 * z2
    dCdSH[16] = SH_C4_0 * xy * (x2 - y2)
    dCdSH[17] = SH_C4_1 * yz * (3*x2 - y2)
    dCdSH[18] = SH_C4_2 * xy * (7*z2 - 1)
    dCdSH[19] = SH_C4_3 * yz * (7*z2 - 3)  # 4*z2*z - 3*x2*z - 3*z*y2
    dCdSH[20] = SH_C4_4 * (35 * z4 - 30 * z2 + 3)
    dCdSH[21] = SH_C4_5 * xz * (7 * z2 - 3)
    dCdSH[22] = SH_C4_6 * (x2 - y2) * (7*z2-1)
    dCdSH[23] = SH_C4_7 * xz * (x2 - 3*y2)
    dCdSH[24] = SH_C4_8 * (x4 - 6 * x2*y2 + y4)
    
    color = color +  \
        dCdSH[16] * sh[16][:, np.newaxis] + \
        dCdSH[17] * sh[17][:, np.newaxis] + \
        dCdSH[18] * sh[18][:, np.newaxis] + \
        dCdSH[19] * sh[19][:, np.newaxis] + \
        dCdSH[20] * sh[20][:, np.newaxis] + \
        dCdSH[21] * sh[21][:, np.newaxis] + \
        dCdSH[22] * sh[22][:, np.newaxis] + \
        dCdSH[23] * sh[23][:, np.newaxis] + \
        dCdSH[24] * sh[24][:, np.newaxis]
    
    if (sh_dim <= 75):
        return color, dCdSH.T
    
    dCdSH[25] = SH_C5_0*y*(-10.0*x2*y2 + 5.0*x4 + y4)  #
    dCdSH[26] = SH_C5_1*xy*z*(x2 - y2)
    dCdSH[27] = SH_C5_2*y*(3.0*x2 - y2)*(9.0*z2 - 1.0)
    dCdSH[28] = SH_C5_3*xy*z*(3.0*z2 - 1.0)  #
    dCdSH[29] = SH_C5_4*y*(14.0*z2 - 21.0*z4 - 1.0)
    dCdSH[30] = SH_C5_5*z*(70.0*z2 - 63.0*z4 - 15.0)  #
    dCdSH[31] = SH_C5_6*x*(14.0*z2 - 21.0*z4 - 1.0)
    dCdSH[32] = SH_C5_7*z*(x2 - y2)*(3.0*z2 - 1.0)
    dCdSH[33] = SH_C5_8*x*(x2 - 3.0*y2)*(9.0*z2 - 1.0)
    dCdSH[34] = SH_C5_9*z*(-6.0*x2*y2 + x4 + y4)
    dCdSH[35] = SH_C5_10*x*(-10.0*x2*y2 + x4 + 5.0*y4)  #
    
    color = color +  \
        dCdSH[25] * sh[25][:, np.newaxis] + \
        dCdSH[26] * sh[26][:, np.newaxis] + \
        dCdSH[27] * sh[27][:, np.newaxis] + \
        dCdSH[28] * sh[28][:, np.newaxis] + \
        dCdSH[29] * sh[29][:, np.newaxis] + \
        dCdSH[30] * sh[30][:, np.newaxis] + \
        dCdSH[31] * sh[31][:, np.newaxis] + \
        dCdSH[32] * sh[32][:, np.newaxis] + \
        dCdSH[33] * sh[33][:, np.newaxis] + \
        dCdSH[34] * sh[34][:, np.newaxis] + \
        dCdSH[35] * sh[35][:, np.newaxis]
    
    return color, dCdSH

def show_out_of_gamut(colors):
    mask = (colors < -0.01) | (colors > 1.01) # relaxed a bit
    col_violation = np.any(mask, axis = 0)
    colors[:, :] = 0
    colors[:, col_violation] = 1

def visualize_palette_shs(palette_shs, num_palettes=6, L=3, edits=None, show_gamut=False):
    if edits != None:
        for e in edits.split(','):
            palette_shs[int(e)] = palette_shs[int(e)] / 4
            
    app = QApplication([])
    #palette_shs[[0, -1], :] = palette_shs[[-1, 0], :]  # swap palettes
    spheres = []
    for i in range(num_palettes):
        item = SphereItem()
        color, dCdSH = sh2color(palette_shs[i].reshape((16, 3)), item.vertices, dim=48)
        
        print("* max", np.max(color))
        print("* min", np.min(color))
        #print(np.max(dCdSH))
        #print(np.min(dCdSH))
        print('---')
        
        if show_gamut:
            show_out_of_gamut(color)
            
        item.set_colors(color.T)
        transform = np.eye(4)
        transform[0, 3] = 3 * (i + 1)
        item.setTransform(transform)
        spheres.append((f"sh{i+1}", item))
        
    sphere_dict = dict(spheres)
    rotate(sphere_dict)
    viewer = Viewer(sphere_dict)
    viewer.show()
    app.exec_()
    
    
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gs", help="the input 3d gaussians path")
    parser.add_argument("--edits", help="which palette gets edited")
    parser.add_argument("--gamut", action="store_true", help="view out-of-gamut or not")
    args = parser.parse_args()

    if args.gs:
        ply_fn = args.gs
        print("Try to load %s ..." % ply_fn)
        gs = load_gs(ply_fn)
    else:
        print("not gaussians file.")
        gs = get_example_gs()

    # Camera info
    tcw = np.array([1.03796196, 0.42017467, 4.67804612])
    Rcw = np.array([[0.89699204,  0.06525223,  0.43720409],
                    [-0.04508268,  0.99739184, -0.05636552],
                    [-0.43974177,  0.03084909,  0.89759429]]).T

    width = int(979)  # 1957  # 979
    height = int(546)  # 1091  # 546

    fx = 581.6273640151177
    fy = 578.140202494143
    cx = width / 2
    cy = height / 2

    twc = np.linalg.inv(Rcw) @ (-tcw)
    
    #weights = torch.from_numpy( gs['weight'] )
    #row_min_weights = weights.min(dim=1, keepdim=True).values
    #row_min_weights = torch.where( row_min_weights < 0, -row_min_weights, 0 )
    #weights = weights + row_min_weights
    #w = weights / weights.sum(dim=1, keepdim=True)
    #print(w)
    
    
    lp_shs = gs['low_palette_shs']
    hp_shs = gs['high_palette_shs'] 
    palette_shs = np.concatenate((lp_shs, hp_shs), axis=1)
    print('--- Gamut loss: ', palette_sh_gamut_loss(lp_shs, hp_shs))
    
    visualize_palette_shs(palette_shs, num_palettes=palette_shs.shape[0], L=3, edits=args.edits, show_gamut=args.gamut)