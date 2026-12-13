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
    
    
def sh2color(sh, ray_dir, dim=108):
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
    color = (dCdSH[0] * sh[0][:, np.newaxis])# + 0.5
    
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
    
    return color

def show_out_of_gamut( colors ):
    mask = (colors < 0) | (colors > 1)
    col_violation = np.any(mask, axis=0)  
    colors[:, :] = 0
    colors[:, col_violation] = 1

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gs", help="the input 3d gaussians path")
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

    lp_shs = gs['low_palette_shs']
    hp_shs = gs['high_palette_shs'] 
    palette_shs = np.concatenate((lp_shs, hp_shs), axis=1)

    #palette_shs[0, :] = palette_shs[0, :] / 4
    
    # create QT application and sphere items
    app = QApplication([])
    
    sh1 = SphereItem()
    c1, _ = sh2color(palette_shs[0, :].reshape((16, 3)), sh1.vertices, dim=48)  # level3
    sh2 = SphereItem()
    c2, _ = sh2color(palette_shs[1, :].reshape((16, 3)), sh2.vertices, dim=48)  # level3
    sh3 = SphereItem()
    c3, _ = sh2color(palette_shs[2, :].reshape((16, 3)), sh3.vertices, dim=48)  # level3
    sh4 = SphereItem()
    c4, _ = sh2color(palette_shs[3, :].reshape((16, 3)), sh4.vertices, dim=48)  # level3
    sh5 = SphereItem()
    c5, _ = sh2color(palette_shs[4, :].reshape((16, 3)), sh5.vertices, dim=48)  # level3
    sh6 = SphereItem()
    c6, _ = sh2color(palette_shs[5, :].reshape((16, 3)), sh6.vertices, dim=48)  # level3


    show_out_of_gamut(c1)
    show_out_of_gamut(c2)
    show_out_of_gamut(c3)
    show_out_of_gamut(c4)
    show_out_of_gamut(c5)
    show_out_of_gamut(c6)
    
    
    sh1.set_colors(c1.T)
    sh2.set_colors(c2.T)
    sh3.set_colors(c3.T)
    sh4.set_colors(c4.T)
    sh5.set_colors(c5.T)
    sh6.set_colors(c6.T)
    
    s = 3.
    a1 = np.eye(4)
    a1[0, 3] = 1 * s
    sh1.setTransform(a1)
    
    a2 = np.eye(4)
    a2[0, 3] = 2 * s
    sh2.setTransform(a2)
    
    a3 = np.eye(4)
    a3[0, 3] = 3 * s
    sh3.setTransform(a3)
    
    a4 = np.eye(4)
    a4[0, 3] = 4 * s
    sh4.setTransform(a4)
    
    a5 = np.eye(4)
    a5[0, 3] = 5 * s
    sh5.setTransform(a5)
    
    a6 = np.eye(4)
    a6[0, 3] = 6 * s
    sh6.setTransform(a6)
    
    items = {"sh1": sh1, "sh2": sh2, "sh3": sh3, "sh4": sh4, "sh5": sh5, "sh6": sh6}
    
    rotate(items)
    viewer = Viewer(items)
    viewer.show()
    app.exec_()