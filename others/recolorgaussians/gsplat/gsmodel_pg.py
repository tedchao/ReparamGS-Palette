import torch
import numpy as np
import gsplatcu as gsc
from gsplat.utils import *
from gsplat.palette_init import *
from gsplat.simplepalettes import *

grey = torch.tensor([[128.0, 128.0]], device='cuda') / 255.

torch.autograd.set_detect_anomaly(True)

class GSFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        pws,
        shs,
        palette,
        weights,
        alphas,
        scales,
        rots,
        us,
        cam
    ):
        # more detail view forward.pdf
        # step1. Transform pw to camera frame,
        # and project it to image.
        us, pcs, depths, du_dpcs = gsc.project(
            pws, cam.Rcw, cam.tcw, cam.fx, cam.fy, cam.cx, cam.cy, True)
      
        # step2. Calculate the 3d Gaussian.
        cov3ds, dcov3d_drots, dcov3d_dscales = gsc.computeCov3D(
            rots, scales, depths, True)
      
        # step3. Calculate the 2d Gaussian.
        cov2ds, dcov2d_dcov3ds, dcov2d_dpcs = gsc.computeCov2D(
            cov3ds, pcs, cam.Rcw, depths, cam.fx, cam.fy, cam.width, cam.height, True)
      
        # step4. get color info
        colors_spec, dcolors_spec_dshs, dcolors_spec_dpws = gsc.sh2Color_2nd(shs, pws, cam.twc, True)
      
        # step5. reconstruct color decomposition
        colors_diff = torch.matmul(weights, palette)  # Shape: (N, 3)
        colors = colors_diff + colors_spec
      
        # step6. Blend the 2d Gaussian to image
        cinv2ds, areas, dcinv2d_dcov2ds = gsc.inverseCov2D(cov2ds, depths, True)
      
        # Splat full colors
        image, contrib, final_tau, patch_range_per_tile, gsid_per_patch =\
            gsc.splat(cam.height, cam.width, 3, us, cinv2ds, alphas, depths, colors, areas)
      
        # Splat diffuse colors only
        image_diff, contrib_diff, final_tau_diff, patch_range_per_tile_diff, gsid_per_patch_diff =\
            gsc.splat(cam.height, cam.width, 3, us, cinv2ds, alphas, depths, colors_diff, areas)
      
        # Store the static parameters in the context
        ctx.cam = cam
      
        # Keep relevant tensors for backward
        ctx.save_for_backward(us, cinv2ds, alphas, palette, weights,
                              depths, colors, colors_diff, image, 
                              contrib, final_tau, patch_range_per_tile, gsid_per_patch,
                              contrib_diff, final_tau_diff, patch_range_per_tile_diff, gsid_per_patch_diff,
                              dcinv2d_dcov2ds, dcov2d_dcov3ds,
                              dcov3d_drots, dcov3d_dscales, dcolors_spec_dshs,
                              du_dpcs, dcov2d_dpcs, dcolors_spec_dpws)
      
        return image, image_diff, depths > 0.2
  
    @staticmethod
    def backward(ctx, dloss_dimage, dloss_dimage_diff, _unused):
        # Retrieve the saved tensors and static parameters
        cam = ctx.cam
      
        us, cinv2ds, alphas, palette, weights, \
            depths, colors, colors_diff, image, \
            contrib, final_tau, patch_range_per_tile, gsid_per_patch, \
            contrib_diff, final_tau_diff, patch_range_per_tile_diff, gsid_per_patch_diff, \
            dcinv2d_dcov2ds, dcov2d_dcov3ds, \
            dcov3d_drots, dcov3d_dscales, dcolors_spec_dshs, \
            du_dpcs, dcov2d_dpcs, dcolors_spec_dpws = ctx.saved_tensors
      
        # Backward through main image (full colors)
        dloss_dus_1, dloss_dcinv2ds_1, dloss_dalphas_1, dloss_dcolors =\
            gsc.splatB(cam.height, cam.width, 3, us, cinv2ds, alphas,
                        depths, colors, contrib, final_tau,
                        patch_range_per_tile, gsid_per_patch, dloss_dimage)
      
        # Backward through diffuse image (colors_diff only)
        dloss_dus_2, dloss_dcinv2ds_2, dloss_dalphas_2, dloss_dcolors_diff =\
            gsc.splatB(cam.height, cam.width, 3, us, cinv2ds, alphas,
                        depths, colors_diff, contrib_diff, final_tau_diff,
                        patch_range_per_tile_diff, gsid_per_patch_diff, dloss_dimage_diff)
      
        # Combine gradients from both splat operations
        dloss_dus = dloss_dus_1 + dloss_dus_2
        dloss_dcinv2ds = dloss_dcinv2ds_1 + dloss_dcinv2ds_2
        dloss_dalphas = dloss_dalphas_1 + dloss_dalphas_2
      
        # dloss_dcolors shape: (N, 1, 3) - gradient from full image
        # dloss_dcolors_diff shape: (N, 1, 3) - gradient from diffuse image
      
        dpc_dpws = cam.Rcw
        dloss_dcov2ds = dloss_dcinv2ds @ dcinv2d_dcov2ds
      
        # backward.pdf equation (3)
        dloss_drots = dloss_dcov2ds @ dcov2d_dcov3ds @ dcov3d_drots
        # backward.pdf equation (4)
        dloss_dscales = dloss_dcov2ds @ dcov2d_dcov3ds @ dcov3d_dscales
      
        # Gradient w.r.t. weights and palette
        # Gradients from both full image and diffuse image
        dloss_dcolors_2d = dloss_dcolors.squeeze(1)  # (N, 3) - from full image
        dloss_dcolors_diff_2d = dloss_dcolors_diff.squeeze(1)  # (N, 3) - from diffuse image
      
        # Combine: both contribute to palette/weights gradients
        dloss_dcolors_combined = dloss_dcolors_2d + dloss_dcolors_diff_2d
      
        dloss_dweights = dloss_dcolors_combined @ palette.T  # Shape: (N, num_palette)
        dloss_dpalette = weights.T @ dloss_dcolors_combined  # Shape: (num_palette, 3)
      
        # backward.pdf equation (5) - SH gradient only from full image
        # dloss_dcolors: (N, 1, 3), dcolors_spec_dshs: (N, 1, 16)
        dloss_dshs = (dloss_dcolors.permute(0, 2, 1) @ dcolors_spec_dshs).permute(0, 2, 1).squeeze()
        dloss_dshs = dloss_dshs.reshape(dloss_dshs.shape[0], -1)
      
        # backward.pdf equation (7) - position gradient only from full image
        dloss_dpws = dloss_dus @ du_dpcs @ dpc_dpws + \
            dloss_dcolors @ dcolors_spec_dpws + \
            dloss_dcov2ds @ dcov2d_dpcs @ dpc_dpws
      
        return dloss_dpws.squeeze(), \
            dloss_dshs, \
            dloss_dpalette, \
            dloss_dweights, \
            dloss_dalphas.squeeze().unsqueeze(1), \
            dloss_dscales.squeeze(), \
            dloss_drots.squeeze(), \
            dloss_dus.squeeze(), \
            None

def get_training_params(gs_set, L, num_palette=5):
    # L: spherical harmonics order
    
    gs = gs_set.gs
    pws = torch.from_numpy(gs['pw']).type(
        torch.float32).to('cuda').requires_grad_()
    rots_raw = torch.from_numpy(gs['rot']).type(
        # the unactivated scales
        torch.float32).to('cuda').requires_grad_()
    scales_raw = get_scales_raw(torch.from_numpy(gs['scale']).type(
        torch.float32).to('cuda')).requires_grad_()
    # the unactivated alphas
    alphas_raw = get_alphas_raw(torch.from_numpy(gs['alpha'][:, np.newaxis]).type(
        torch.float32).to('cuda')).requires_grad_()
    
    # spherical harmonics for encoding colors, "-1" since DC term is decomposed as palette and weights
    shs = 1e-3 * torch.rand(gs['sh'].shape[0], 3 * 5, device='cuda').type(torch.float32) # 3 channels and 5 coeffs (only for 2nd order)
    
    # chroma palette
    #ab_palette_raw = torch.rand(palette_size-1, 2, device='cuda').requires_grad_() # `-1` since the first one should be grey (0.5,0.5)
    #palette_raw = torch.rand(num_palette, 3, device='cuda').requires_grad_() # test with arbitrary ab palette first
    
    view_dirs = get_view_directions(gs_set)
    anchor_views = select_3_anchor_views(view_dirs)
    palette_init = get_initial_palette(gs_set, anchor_views, palette_size=num_palette)
  
    # Ensure unique palette colors
    unique_colors = torch.unique(palette_init, dim=0)
    while unique_colors.shape[0] < num_palette:
      # Add random colors to fill missing slots
      num_missing = num_palette - unique_colors.shape[0]
      new_colors = torch.rand(num_missing, 3, device='cuda')
      palette_init = torch.cat([unique_colors, new_colors], dim=0)
      unique_colors = torch.unique(palette_init, dim=0)
      
    palette_init = unique_colors[:num_palette]

    print('Initial Palette:\n', palette_init * 255.)
    
    palette_img = np.clip( 0, 255, palette2swatch( palette_init.cpu().numpy() ) * 255. ).astype( np.uint8 )
    save_image_to_file( palette_img, 'init_palette.png', clobber = True )
    
    # Initialize palette_raw using INVERSE SIGMOID (logit)
    palette_clamped = torch.clamp(palette_init, min=1e-7, max=1.0-1e-7)
    palette_raw = torch.logit(palette_clamped).requires_grad_()
    
    # chroma palette (in polar coordiantes to maintain counterclockwise order)
    #outer_palette_size = num_palette-1
    #radii_raw = torch.log(torch.exp(torch.full((outer_palette_size,), 0.05)) - 1.0).to('cuda')  # 0.2 is a reasonable start
    #deltas_raw = torch.log(torch.exp(torch.full((outer_palette_size,), 2*torch.pi/outer_palette_size)) - 1.0).to('cuda')
    #radii_raw, deltas_raw = init_polar_palette(num_palette)
    
    # weights
    weights_raw = torch.torch.rand(gs['sh'].shape[0], num_palette, device='cuda').type(torch.float32).requires_grad_()
    
    # save pre-optimized palette
    #print('save pre-optimized palette.')
    #ab_palette_outer = polar_to_cart_ab_palette(radii_raw, deltas_raw)
    #save_palette_plot(ab_palette_outer, -1)
    
    #radii_raw = radii_raw.requires_grad_()
    #deltas_raw = deltas_raw.requires_grad_()

    palette_raw = palette_raw.requires_grad_()
    shs = shs.requires_grad_()
    
    params = {"pws": pws, 
              "shs": shs,
              "palette_raw": palette_raw, 
              "weights_raw": weights_raw,
              "alphas_raw": alphas_raw, 
              "scales_raw": scales_raw, 
              "rots_raw": rots_raw}

    adam_params = [
      {"params": [pws],        "lr": 0.001,    "name": "pws"},
      {"params": [shs],        "lr": 0.005,    "name": "shs"}, 
      {"params": [palette_raw],"lr": 0.008,    "name": "palette_raw"},   # 0.008 was used
      {"params": [weights_raw],"lr": 0.008,    "name": "weights_raw"},
      {"params": [alphas_raw], "lr": 0.05,     "name": "alphas_raw"},
      {"params": [scales_raw], "lr": 0.005,    "name": "scales_raw"},
      {"params": [rots_raw],   "lr": 0.001,    "name": "rots_raw"},
    ]

    return params, adam_params


def update_params(optimizer, params, new_params):
    for group in optimizer.param_groups:
      if group['name'] not in ('palette_raw'):
        param_new = new_params[group["name"]]
        state = optimizer.state.get(group['params'][0], None)
        if state is not None:
            state["exp_avg"] = torch.cat(
                (state["exp_avg"], torch.zeros_like(param_new)), dim=0)
            state["exp_avg_sq"] = torch.cat(
                (state["exp_avg_sq"], torch.zeros_like(param_new)), dim=0)
            del optimizer.state[group['params'][0]]
            group["params"][0] = torch.nn.Parameter(
                torch.cat((group["params"][0], param_new), dim=0).requires_grad_(True))
            optimizer.state[group['params'][0]] = state
            params[group["name"]] = group["params"][0]
        else:
            group["params"][0] = torch.nn.Parameter(
                torch.cat((group["params"][0], param_new), dim=0).requires_grad_(True))
            params[group["name"]] = group["params"][0]


def prune_params(optimizer, params, mask):
    for group in optimizer.param_groups:
      if group['name'] not in ('palette_raw'):
        state = optimizer.state.get(group['params'][0], None)
        if state is not None:
            state["exp_avg"] = state["exp_avg"][mask]
            state["exp_avg_sq"] = state["exp_avg_sq"][mask]
            del optimizer.state[group['params'][0]]
            group["params"][0] = torch.nn.Parameter(
                (group["params"][0][mask].requires_grad_(True)))
            optimizer.state[group['params'][0]] = state
            params[group["name"]] = group["params"][0]
        else:
            group["params"][0] = torch.nn.Parameter(
                group["params"][0][mask].requires_grad_(True))
            params[group["name"]] = group["params"][0]


class GSModel(torch.nn.Module):
    def __init__(self, sense_size, max_steps, sh_order=3, num_palette=5):
        super().__init__()
        self.cunt = None
        self.grad_accum = None
        self.cam = None
        self.sh_order = sh_order
        self.num_palette = num_palette
        self.grad_threshold = 4e-7
        self.scale_threshold = 0.01 * sense_size
        self.alpha_threshold = 0.005
        #self.grad_threshold = 1e-7  # allow more Gaussians to survive
        #self.scale_threshold = 0.02 * sense_size  # relax small scale pruning
        #self.alpha_threshold = 0.001  # allow even lower alpha to stay
        self.big_threshold = 0.1 * sense_size
        self.reset_alpha_val = 0.01
        self.iteration = 0
        self.pws_lr_scheduler = get_expon_lr_func(lr_init=1e-4 * sense_size,
                                                  lr_final=1e-6 * sense_size,
                                                  lr_delay_mult=0.01,
                                                  max_steps=max_steps)

    def forward(
            self,
            pws,
            shs,
            palette_raw,
            weights_raw,
            alphas_raw,
            scales_raw,
            rots_raw,
            cam):
        
        self.cam = cam
        # us is not involved in the forward,
        # but in order to obtain the dloss_dus, we need to pass it to GSModel.
        self.us = torch.zeros([pws.shape[0], 2], dtype=torch.float32,
                              device='cuda', requires_grad=True)
        # Limit the value of alphas: 0 < alphas < 1
        alphas = get_alphas(alphas_raw)
        # Limit the value of scales > 0
        scales = get_scales(scales_raw)
        # Limit the value of rot, normal of rots is 1
        rots = get_rots(rots_raw)
        
        # only use 2nd order SH for representing specular reflection
        #shs = torch.cat([torch.zeros(shs.shape[0], 12, device='cuda'), shs, torch.zeros(shs.shape[0], 21, device='cuda')], dim=1)
        palette = get_palette(palette_raw)
        weights = torch.softmax(weights_raw, dim=1)
        
        # apply GSfunction (forward)
        image, image_diff, self.mask = GSFunction.apply(pws, shs, palette, weights, alphas, scales, rots, self.us, cam)         
        return image, image_diff, palette, weights  # return weights for computing sparsity loss

    def update_density_info(self):
        """
        calculate average grad of image points.
        # do it after backward
        """
        dloss_dus = self.us.grad
        with torch.no_grad():
            grad = torch.norm(dloss_dus, dim=-1, keepdim=True)

            if self.cunt is None:
                self.grad_accum = grad
                self.cunt = self.mask.to(torch.int32)
            else:
                self.cunt += self.mask
                self.grad_accum[self.mask] += grad[self.mask]
        del self.us.grad
        del self.mask

    def update_gaussian_density(self, params, optimizer):
        # prune too small or too big gaussian
        selected_by_small_alpha = params["alphas_raw"].squeeze() < get_alphas_raw(self.alpha_threshold)
        selected_by_big_scale = torch.max(params["scales_raw"], axis=1)[0] > get_scales_raw(self.big_threshold)
        selected_for_prune = torch.logical_or(selected_by_small_alpha, selected_by_big_scale)
        selected_for_remain = torch.logical_not(selected_for_prune)
        prune_params(optimizer, params, selected_for_remain)

        grads = self.grad_accum.squeeze()[selected_for_remain] / self.cunt[selected_for_remain]
        grads[grads.isnan()] = 0.0

        pws = params["pws"]
        shs = params["shs"]
        palette_raw = params["palette_raw"]
        weights_raw = params["weights_raw"]
        
        #ab_palette_raw = params["ab_palette_raw"]
        alphas = get_alphas(params["alphas_raw"])
        scales = get_scales(params["scales_raw"])
        rots = get_rots(params["rots_raw"])
        
        selected_by_grad = grads >= self.grad_threshold
        selected_by_scale = torch.max(scales, axis=1)[0] <= self.scale_threshold

        selected_for_clone = torch.logical_and(selected_by_grad, selected_by_scale)
        selected_for_split = torch.logical_and(selected_by_grad, torch.logical_not(selected_by_scale))

        # clone gaussians
        pws_cloned = pws[selected_for_clone]
        shs_cloned = shs[selected_for_clone]
        weights_raw_cloned = weights_raw[selected_for_clone]
        alphas_cloned = alphas[selected_for_clone]
        scales_cloned = scales[selected_for_clone]
        rots_cloned = rots[selected_for_clone]

        # split gaussians
        # try:
        #     Cov3d = compute_cov_3d_torch(
        #         scales[selected_for_split], rots[selected_for_split])
        #     multi_normal = torch.distributions.MultivariateNormal(
        #         loc=pws[selected_for_split], covariance_matrix=Cov3d)
        #     pws_splited = multi_normal.sample()  # sampling new pw for splited gaussian
        # except Exception as e:
        #     print(e)

        rots_splited = rots[selected_for_split]
        means = torch.zeros((rots_splited.size(0), 3), device="cuda")
        stds = scales[selected_for_split]
        samples = torch.normal(mean=means, std=stds)
        # sampling new pw for splited gaussian
        pws_splited = pws[selected_for_split] + \
            rotate_vector_by_quaternion(rots_splited, samples)
        alphas_splited = alphas[selected_for_split]
        scales[selected_for_split] = scales[selected_for_split] / 1.6  # splited gaussian will go smaller
        scales_splited = scales[selected_for_split]
        shs_splited = shs[selected_for_split]
        weights_raw_splited = weights_raw[selected_for_split]

        new_params = {"pws": torch.cat([pws_cloned, pws_splited]),
                      "shs": torch.cat([shs_cloned, shs_splited]),
                      "palette_raw": palette_raw,
                      "weights_raw": torch.cat([weights_raw_cloned, weights_raw_splited]),
                      "alphas_raw": get_alphas_raw(torch.cat([alphas_cloned, alphas_splited])),
                      "scales_raw": get_scales_raw(torch.cat([scales_cloned, scales_splited])),
                      "rots_raw": torch.cat([rots_cloned, rots_splited])}

        # debug = True
        # if (debug):
        #     rgb = torch.Tensor([1, 0, 0]).to(torch.float32).to('cuda')
        #     flat_shs = (rgb - 0.5) / 0.28209479177387814
        #     flat_shs = flat_shs.repeat(new_params['pws'].shape[0], 1)
        #     new_params['shs'] = flat_shs
        #     debug_gs = {"pws": torch.cat([params["pws"], new_params["pws"]]),
        #                 "shs": torch.cat([params["shs"], new_params["shs"]]),
        #                 "alphas_raw": torch.cat([params["alphas_raw"], new_params["alphas_raw"]]),
        #                 "scales_raw": torch.cat([params["scales_raw"], new_params["scales_raw"]]),
        #                 "rots_raw": torch.cat([params["rots_raw"], new_params["rots_raw"]])}

        update_params(optimizer, params, new_params)
        print("---------------------")
        print("gaussian density update report")
        prune_n = int(torch.sum(selected_for_prune))
        clone_n = int(torch.sum(selected_for_clone))
        split_n = int(torch.sum(selected_for_split))
        print("pruned num: ", prune_n)
        print("cloned num: ", clone_n)
        print("splited num: ", split_n)
        print("total gaussian number: ", params['pws'].shape[0])
        print("---------------------")
        self.grad_accum = None
        self.cunt = None

    def reset_alpha(self, params, optimizer):
        reset_alpha_raw_val = get_alphas_raw(self.reset_alpha_val)
        rest_mask = params['alphas_raw'] > reset_alpha_raw_val
        params['alphas_raw'][rest_mask] = torch.ones_like(
            params['alphas_raw'])[rest_mask] * reset_alpha_raw_val
        alpha_param = list(
            filter(lambda x: x["name"] == "alphas_raw", optimizer.param_groups))[0]
        state = optimizer.state.get(alpha_param['params'][0], None)
        state["exp_avg"] = torch.zeros_like(params['alphas_raw'])
        state["exp_avg_sq"] = torch.zeros_like(params['alphas_raw'])
        del optimizer.state[alpha_param['params'][0]]
        optimizer.state[alpha_param['params'][0]] = state

    def update_pws_lr(self, optimizer):
        pws_lr = self.pws_lr_scheduler(self.iteration)
        pws_param = list(
            filter(lambda x: x["name"] == "pws", optimizer.param_groups))[0]
        pws_param['lr'] = pws_lr
        self.iteration += 1
      