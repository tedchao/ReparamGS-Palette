/* Copyright:
 * This file is part of gsplatcu.
 * (c) Liu Yang
 * For the full license information, please view the LICENSE file.
 */

#include "kernel.cuh"
#include "matrix.cuh"

#define MIN_DEPTH (0.2)
#define BAD_MARKER (-1.f)
#define MAX_SPLAT_DIM 8

inline __device__ void fetch2shared(
    int32_t n,
    const bool is_backward,
    const int2 range,
    const int *__restrict__ gsid_per_patch,
    const float2 *__restrict__ us,
    const float3 *__restrict__ cinv2ds,
    const float *__restrict__ alphas,
    const int splat_dim,
    const float *__restrict__ weights_lums,
    float2 *shared_pos2d,
    float3 *shared_cinv2d,
    float *shared_alpha,
    float *shared_weight_lum,
    int *shared_gsid)
{   
    //int splat_dim = 3;
    int i = blockDim.x * threadIdx.y + threadIdx.x;  // block idx
    int j; // patch idx
    if (is_backward == true)
        j = range.y - n * BLOCK_SIZE - i - 1;
    else
        j = range.x + n * BLOCK_SIZE + i;

    if (j < range.y && j >= range.x)
    {
        int gs_id = gsid_per_patch[j];
        shared_gsid[i] = gs_id;
        shared_pos2d[i] = us[gs_id];
        shared_cinv2d[i] = cinv2ds[gs_id];
        shared_alpha[i] = alphas[gs_id];
        
        // copy 6 floats manually
        #pragma unroll
        for (int k = 0; k < splat_dim; ++k) {
          shared_weight_lum[i * splat_dim + k] = weights_lums[gs_id * splat_dim + k];
        }
    }
}


__global__ void createKeys(
    const int gs_num,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ patch_offset_per_gs,
    const uint4* __restrict__ rects,
    const dim3 grid,
    uint64_t* __restrict__ patch_keys,
    int* __restrict__ gsid_per_patch)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= gs_num)
        return;

    const float depth = depths[i];
    if (depth < MIN_DEPTH)
        return;

    uint32_t off = (i == 0) ? 0 : patch_offset_per_gs[i - 1];
    uint4 rect = rects[i];

    for (uint y = rect.y; y < rect.w; y++)
    {
        for (uint x = rect.x; x < rect.z; x++)
        {
            uint64_t key = (y * grid.x + x);
            key <<= 32;
            uint32_t depth_cm = depth * 1000; // mm
            key |= depth_cm;
            patch_keys[off] = key;
            gsid_per_patch[off] = i;
            off++;
        }
    }
}


__global__ void getRects(
    const int gs_num,
    const float* __restrict__ us,
    int2* __restrict__ areas,
    float* __restrict__ depths,
    const dim3 grid,
    uint4 *__restrict__ gs_rects,
    uint* __restrict__ patch_num_per_gs)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gs_num)
        return;

    patch_num_per_gs[idx] = 0;

    if (depths[idx] < MIN_DEPTH)
        return;

    float2 u = { us[2 * idx], us[2 * idx + 1]};

    float xs = areas[idx].x;
    float ys = areas[idx].y;

    uint4 rect = {
        min(grid.x, max((int)0, (int)((u.x - xs) / BLOCK))),            // min_x
        min(grid.y, max((int)0, (int)((u.y - ys) / BLOCK))),            // min_y
        min(grid.x, max((int)0, (int)(DIV_ROUND_UP(u.x + xs, BLOCK)))), // max_x
        min(grid.y, max((int)0, (int)(DIV_ROUND_UP(u.y + ys, BLOCK))))  // max_y
    };

    uint n = (rect.w - rect.y) * (rect.z - rect.x);

    if (n == 0)
    {
        depths[idx] = BAD_MARKER;
        areas[idx] = {0, 0};
        return;
    }
    gs_rects[idx] = rect;
    patch_num_per_gs[idx] = n;
}


__global__ void getRanges(
    const int patch_num,
    const uint64_t *__restrict__ patch_keys,
    int2 *__restrict__ patch_range_per_tile)
{
    const int cur_patch = blockIdx.x * blockDim.x + threadIdx.x;

    if (cur_patch >= patch_num)
        return;

    const int prv_patch = cur_patch == 0 ? 0 : cur_patch - 1;

    uint32_t cur_tile = patch_keys[cur_patch] >> 32;
    uint32_t prv_tile = patch_keys[prv_patch] >> 32;

    if (cur_patch == 0)
        patch_range_per_tile[cur_tile].x = 0;
    else if (cur_patch == patch_num - 1)
        patch_range_per_tile[cur_tile].y = patch_num;

    if (prv_tile != cur_tile)
    {
        patch_range_per_tile[prv_tile].y = cur_patch;
        patch_range_per_tile[cur_tile].x = cur_patch;
    }
}


__global__ void draw __launch_bounds__(BLOCK *BLOCK)(
    const int width,
    const int height,
    const int splat_dim,
    const int2 *__restrict__ patch_range_per_tile,
    const int *__restrict__ gsid_per_patch,
    const float2 *__restrict__ us,
    const float3 *__restrict__ cinv2ds,
    const float *__restrict__ alphas,
    const float *__restrict__ weights_lums,
    float *__restrict__ layer_L0,
    int *__restrict__ contrib,
    float *__restrict__ final_tau)

{   
    //int splat_dim = 3;
    
    /*
    More details are discussed in section 5 of the forward.pdf
    */
    const uint2 tile = {blockIdx.x, blockIdx.y};
    const uint2 pix = {tile.x * BLOCK + threadIdx.x,
                       tile.y * BLOCK + threadIdx.y};

    const int tile_idx = tile.y * gridDim.x + tile.x;
    const uint32_t pix_idx = width * pix.y + pix.x;

    const bool inside = pix.x < width && pix.y < height;
    const int2 range = patch_range_per_tile[tile_idx];

    const int gs_num = range.y - range.x;

    // not patch for this tile.
    if (gs_num == 0)
        return;

    bool thread_is_finished = !inside;

    __shared__ float2 shared_pos2d[BLOCK_SIZE];
    __shared__ float3 shared_cinv2d[BLOCK_SIZE];
    __shared__ float shared_alpha[BLOCK_SIZE];
    __shared__ float shared_weight_lum[BLOCK_SIZE * MAX_SPLAT_DIM]; // 6 floats per Gaussian
    __shared__ int shared_gsid[BLOCK_SIZE];

    float final_weight_lum[MAX_SPLAT_DIM];
    
    for (int k = 0; k < splat_dim; ++k) {
      final_weight_lum[k] = 0.f;
    }

    float tau = 1.0f;

    int cont = 0;
    int cont_tmp = 0;

    // for all 2d gaussian
    for (int i = 0; i < gs_num; i++)
    {
        int finished_thread_num = __syncthreads_count(thread_is_finished);

        if (finished_thread_num == BLOCK_SIZE)
            break;

        int j = i % BLOCK_SIZE;

        if (j == 0)
        {
            // fetch 2d gaussian data to share memory
            fetch2shared(i / BLOCK_SIZE,
                         false,
                         range,
                         gsid_per_patch,
                         us,
                         cinv2ds,
                         alphas,
                         splat_dim,
                         weights_lums,
                         shared_pos2d,
                         shared_cinv2d,
                         shared_alpha,
                         shared_weight_lum,
                         shared_gsid);
            __syncthreads();
        }

        if (thread_is_finished)
            continue;

        // get 2d gaussian info for current tile (pix share the same info within the tile)
        float2 u = shared_pos2d[j];
        float3 cinv = shared_cinv2d[j];
        float alpha = shared_alpha[j];
        float* wl = &shared_weight_lum[j * splat_dim]; // 6 floats for Gaussian j
        float2 d = u - pix;

        cont_tmp = cont_tmp + 1;

        // forward.pdf (F.5.1)
        // mahalanobis squared distance for 2d gaussian to this pix
        float maha_dist = max(0.0f, mahaSqDist(cinv, d));

        float alpha_prime = min(0.99f, alpha * exp(-0.5f * maha_dist));
        if (alpha_prime < 0.002f)
            continue;

        // forward.pdf (F.5)
        // Blend into final_weight_lum
        #pragma unroll
        for (int k = 0; k < splat_dim; ++k) {
          final_weight_lum[k] += tau * alpha_prime * wl[k];
        }
        cont = cont_tmp; // how many gs contribute to this pixel.

        // forward.pdf (F.5.2)
        tau = tau * (1.f - alpha_prime);

        if (tau < 0.0001f)
        {
            thread_is_finished = true;
            continue;
        }
    }

    if (inside)
    {
        // write out 6 channels to layer_L0
        #pragma unroll
        for (int k = 0; k < splat_dim; ++k) {
          layer_L0[k * height * width + pix_idx] = final_weight_lum[k];
        }
        contrib[pix_idx] = cont;
        final_tau[pix_idx] = tau;
    }
}


__global__ void inverseCov2D(
    int gs_num,
    const float3 *__restrict__ cov2ds,
    float *__restrict__ depths,
    float3 *__restrict__ cinv2ds,
    int2 *__restrict__ areas,
    float *__restrict__ dcinv2d_dcov2ds)
{
    // compute inverse of cov2d
    // Determine the drawing area of 2d Gaussian.

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= gs_num)
        return;

    if (depths[i] < MIN_DEPTH)
        return;

    // forward.pdf (F.5.3)
    const float3 cov2d = cov2ds[i];
    const float a = cov2d.x;
    const float b = cov2d.y;
    const float c = cov2d.z;

    // forward.pdf (F.5.3)
    const float det_inv = 1.f / (a * c - b * b);
    if (isnan(det_inv))
    {
        depths[i] = BAD_MARKER;
        return;
    }

    cinv2ds[i] = {det_inv * c, -det_inv * b, det_inv * a};
    areas[i] = {(int)ceil(3 * sqrt(abs(a))), (int)ceil(3 * sqrt(abs(c)))};

    if (dcinv2d_dcov2ds != nullptr)
    {
        // backward.pdf (B.5.3)
        const float det2_inv = det_inv * det_inv;
        dcinv2d_dcov2ds[i * 9 + 0] = -c * c * det2_inv;
        dcinv2d_dcov2ds[i * 9 + 1] = 2 * b * c * det2_inv;
        dcinv2d_dcov2ds[i * 9 + 2] = -a * c * det2_inv + det_inv;
        dcinv2d_dcov2ds[i * 9 + 3] = b * c * det2_inv;
        dcinv2d_dcov2ds[i * 9 + 4] = -2 * b * b * det2_inv - det_inv;
        dcinv2d_dcov2ds[i * 9 + 5] = a * b * det2_inv;
        dcinv2d_dcov2ds[i * 9 + 6] = -a * c * det2_inv + det_inv;
        dcinv2d_dcov2ds[i * 9 + 7] = 2 * a * b * det2_inv;
        dcinv2d_dcov2ds[i * 9 + 8] = -a * a * det2_inv;
    }
}

__global__ void computeCov3D(
    int32_t gs_num,
    const float4 *__restrict__ rots,
    const float3 *__restrict__ scales,
    const float *__restrict__ depths,
    float *__restrict__ cov3ds,
    float *__restrict__ dcov3d_drots,
    float *__restrict__ dcov3d_dscales)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= gs_num)
        return;

    if (depths[i] < MIN_DEPTH)
        return;
    const float4 rot = rots[i];
    const float3 s = scales[i];
    const float w = rot.x;
    const float x = rot.y;
    const float y = rot.z;
    const float z = rot.w;
    const float s0 = s.x;
    const float s1 = s.y;
    const float s2 = s.z;
    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    const float xy = x * y;
    const float xz = x * z;
    const float yz = y * z;
    const float xw = x * w;
    const float yw = y * w;
    const float zw = z * w;

    Matrix<3, 3> R = {
        1.f - 2.f * (yy + zz), 2.f * (xy - zw), 2.f * (xz + yw),
        2.f * (xy + zw), 1.f - 2.f * (xx + zz), 2.f * (yz - xw),
        2.f * (xz - yw), 2.f * (yz + xw), 1.f - 2.f * (xx + yy)};

    Matrix<3, 3> M = {
        R(0, 0) * s0, R(0, 1) * s1, R(0, 2) * s2,
        R(1, 0) * s0, R(1, 1) * s1, R(1, 2) * s2,
        R(2, 0) * s0, R(2, 1) * s1, R(2, 2) * s2};
    // forward.pdf (F.2)
    Matrix<3, 3> Sigma = M * M.transpose();

    cov3ds[i * 6 + 0] = Sigma(0, 0);
    cov3ds[i * 6 + 1] = Sigma(0, 1);
    cov3ds[i * 6 + 2] = Sigma(0, 2);
    cov3ds[i * 6 + 3] = Sigma(1, 1);
    cov3ds[i * 6 + 4] = Sigma(1, 2);
    cov3ds[i * 6 + 5] = Sigma(2, 2);

    if (dcov3d_drots != nullptr && dcov3d_dscales != nullptr)
    {
        Matrix<6, 9> dcov3d_dm = {2 * M(0, 0), 2 * M(0, 1), 2 * M(0, 2), 0, 0, 0, 0, 0, 0,
                                  M(1, 0), M(1, 1), M(1, 2), M(0, 0), M(0, 1), M(0, 2), 0, 0, 0,
                                  M(2, 0), M(2, 1), M(2, 2), 0, 0, 0, M(0, 0), M(0, 1), M(0, 2),
                                  0, 0, 0, 2 * M(1, 0), 2 * M(1, 1), 2 * M(1, 2), 0, 0, 0,
                                  0, 0, 0, M(2, 0), M(2, 1), M(2, 2), M(1, 0), M(1, 1), M(1, 2),
                                  0, 0, 0, 0, 0, 0, 2 * M(2, 0), 2 * M(2, 1), 2 * M(2, 2)};
        Matrix<9, 4> dm_rot = {0, 0, -4 * s0 * y, -4 * s0 * z,
                               -2 * s1 * z, 2 * s1 * y, 2 * s1 * x, -2 * s1 * w,
                               2 * s2 * y, 2 * s2 * z, 2 * s2 * w, 2 * s2 * x,
                               2 * s0 * z, 2 * s0 * y, 2 * s0 * x, 2 * s0 * w,
                               0, -4 * s1 * x, 0, -4 * s1 * z,
                               -2 * s2 * x, -2 * s2 * w, 2 * s2 * z, 2 * s2 * y,
                               -2 * s0 * y, 2 * s0 * z, -2 * s0 * w, 2 * s0 * x,
                               2 * s1 * x, 2 * s1 * w, 2 * s1 * z, 2 * s1 * y,
                               0, -4 * s2 * x, -4 * s2 * y, 0};
        Matrix<9, 3> dm_scale = {R(0, 0), 0, 0,
                                 0, R(0, 1), 0,
                                 0, 0, R(0, 2),
                                 R(1, 0), 0, 0,
                                 0, R(1, 1), 0,
                                 0, 0, R(1, 2),
                                 R(2, 0), 0, 0,
                                 0, R(2, 1), 0,
                                 0, 0, R(2, 2)};
        // backward.pdf (B.2a)
        Matrix<6, 4> dcov3d_drot = dcov3d_dm * dm_rot;
        // backward.pdf (B.2b)
        Matrix<6, 3> dcov3d_dscale = dcov3d_dm * dm_scale;

        // copy to global memory
        const int offset_dr = i * 24;
        for (int j = 0; j < 24; j++)
        {
            dcov3d_drots[offset_dr + j] = dcov3d_drot(j);
        }
        const int offset_ds = i * 18;
        for (int j = 0; j < 18; j++)
        {
            dcov3d_dscales[offset_ds + j] = dcov3d_dscale(j);
        }
    }
}

__global__ void computeCov2D(
    int32_t gs_num,
    const float *__restrict__ cov3ds,
    const float3 *__restrict__ pcs,
    const float *__restrict__ Rcw,
    const float *__restrict__ depths,
    const float focal_x,
    const float focal_y,
    const float tan_fovx,
    const float tan_fovy,
    float3 *__restrict__ cov2ds,
    float *__restrict__ dcov2d_dcov3ds,
    float *__restrict__ dcov2d_dpcs)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= gs_num)
        return;

    if(depths[i] < MIN_DEPTH)
        return;

    float3 pc = pcs[i];
    float x = pc.x;
    float y = pc.y;
    const float z = pc.z;
    const float a = cov3ds[i * 6 + 0];
    const float b = cov3ds[i * 6 + 1];
    const float c = cov3ds[i * 6 + 2];
    const float d = cov3ds[i * 6 + 3];
    const float e = cov3ds[i * 6 + 4];
    const float f = cov3ds[i * 6 + 5];

    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    x = min(limx, max(-limx, x / z)) * z;
    y = min(limy, max(-limy, y / z)) * z;


    float z2 = z * z;

    Matrix<3, 3> R = {
        Rcw[0], Rcw[1], Rcw[2],
        Rcw[3], Rcw[4], Rcw[5],
        Rcw[6], Rcw[7], Rcw[8]};

    Matrix<2, 3> J = {
        focal_x / z, 0.0f, -(focal_x * x) / z2,
        0.0f, focal_y / z, -(focal_y * y) / z2};

    Matrix<3, 3> Sigma = {
        a, b, c,
        b, d, e,
        c, e, f};

    Matrix<2, 3> M = J * R;

    // forward.pdf (F.3)
    Matrix<2, 2> Sigma_prime = M * Sigma * M.transpose();

    // make sure the cov2d is not too small.
    cov2ds[i] = {Sigma_prime(0, 0) + 0.3f,
                 Sigma_prime(0, 1),
                 Sigma_prime(1, 1) + 0.3f};

    if (dcov2d_dcov3ds != nullptr && dcov2d_dpcs != nullptr)
    {
        // backward.pdf (B.3a)
        Matrix<3, 6> dcov2d_dcov3d = {M(0, 0) * M(0, 0),
                                      2 * M(0, 0) * M(0, 1),
                                      2 * M(0, 0) * M(0, 2),
                                      M(0, 1) * M(0, 1),
                                      2 * M(0, 1) * M(0, 2),
                                      M(0, 2) * M(0, 2),
                                      M(0, 0) * M(1, 0),
                                      M(0, 0) * M(1, 1) + M(0, 1) * M(1, 0),
                                      M(0, 0) * M(1, 2) + M(0, 2) * M(1, 0),
                                      M(0, 1) * M(1, 1),
                                      M(0, 1) * M(1, 2) + M(0, 2) * M(1, 1),
                                      M(0, 2) * M(1, 2),
                                      M(1, 0) * M(1, 0),
                                      2 * M(1, 0) * M(1, 1),
                                      2 * M(1, 0) * M(1, 2),
                                      M(1, 1) * M(1, 1),
                                      2 * M(1, 1) * M(1, 2),
                                      M(1, 2) * M(1, 2)};

        Matrix<3, 6> dcov2d_dm = {2 * a * M(0, 0) + 2 * b * M(0, 1) + 2 * c * M(0, 2),
                                  2 * b * M(0, 0) + 2 * d * M(0, 1) + 2 * e * M(0, 2),
                                  2 * c * M(0, 0) + 2 * e * M(0, 1) + 2 * f * M(0, 2),
                                  0, 0, 0,
                                  a * M(1, 0) + b * M(1, 1) + c * M(1, 2),
                                  b * M(1, 0) + d * M(1, 1) + e * M(1, 2),
                                  c * M(1, 0) + e * M(1, 1) + f * M(1, 2),
                                  a * M(0, 0) + b * M(0, 1) + c * M(0, 2),
                                  b * M(0, 0) + d * M(0, 1) + e * M(0, 2),
                                  c * M(0, 0) + e * M(0, 1) + f * M(0, 2),
                                  0, 0, 0,
                                  2 * a * M(1, 0) + 2 * b * M(1, 1) + 2 * c * M(1, 2),
                                  2 * b * M(1, 0) + 2 * d * M(1, 1) + 2 * e * M(1, 2),
                                  2 * c * M(1, 0) + 2 * e * M(1, 1) + 2 * f * M(1, 2)};

        const float z2_inv = 1.f / (z * z);
        const float z3_inv = z2_inv / z;
        Matrix<6, 3> dm_dpc = {-focal_x * R(2, 0) * z2_inv, 0, -focal_x * R(0, 0) * z2_inv + 2 * focal_x * R(2, 0) * x * z3_inv,
                               -focal_x * R(2, 1) * z2_inv, 0, -focal_x * R(0, 1) * z2_inv + 2 * focal_x * R(2, 1) * x * z3_inv,
                               -focal_x * R(2, 2) * z2_inv, 0, -focal_x * R(0, 2) * z2_inv + 2 * focal_x * R(2, 2) * x * z3_inv,
                               0, -focal_y * R(2, 0) * z2_inv, -focal_y * R(1, 0) * z2_inv + 2 * focal_y * R(2, 0) * y * z3_inv,
                               0, -focal_y * R(2, 1) * z2_inv, -focal_y * R(1, 1) * z2_inv + 2 * focal_y * R(2, 1) * y * z3_inv,
                               0, -focal_y * R(2, 2) * z2_inv, -focal_y * R(1, 2) * z2_inv + 2 * focal_y * R(2, 2) * y * z3_inv};

        // backward.pdf (B.3b)
        Matrix<3, 3> dcov2d_dpc = dcov2d_dm * dm_dpc;

        // copy to global memory
        const int offset_dpc = i * 9;
        for (int j = 0; j < 9; j++)
        {
            dcov2d_dpcs[offset_dpc + j] = dcov2d_dpc(j);
        }
        const int offset_dcov3d = i * 18;
        for (int j = 0; j < 18; j++)
        {
            dcov2d_dcov3ds[offset_dcov3d + j] = dcov2d_dcov3d(j);
        }
    }
}


__global__ void project(
    int32_t gs_num,
    const float3 *__restrict__ pws,
    const float *__restrict__ Rcw,
    const float3 *__restrict__ tcw,
    const float focal_x,
    const float focal_y,
    const float center_x,
    const float center_y,
    float2 *__restrict__ us,
    float3 *__restrict__ pcs,
    float *__restrict__ depths,
    float *__restrict__ du_dpcs)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= gs_num)
        return;

    Matrix<3, 1> pw = {pws[i].x, pws[i].y, pws[i].z};

    Matrix<3, 1> t = {tcw[0].x, tcw[0].y, tcw[0].z};

    Matrix<3, 3> R = {
        Rcw[0], Rcw[1], Rcw[2],
        Rcw[3], Rcw[4], Rcw[5],
        Rcw[6], Rcw[7], Rcw[8]};

    // forward.pdf (F.1.1)
    Matrix<3, 1> pc = R * pw + t;

    const float x = pc(0);
    const float y = pc(1);
    const float z = pc(2);

    if (z < MIN_DEPTH)
    {
        depths[i] = BAD_MARKER;
        return;
    }

    const float z_inv = 1.f / z;
    const float z2_inv = z_inv * z_inv;

    const float x_focal_x = x * focal_x;
    const float y_focal_y = y * focal_y;

    // forward.pdf (F.1.2)
    const float u0 = x_focal_x * z_inv + center_x;
    const float u1 = y_focal_y * z_inv + center_y;

    // make sure the cov2d is not too small.
    us[i] = {u0, u1};
    pcs[i] = {x, y, z};
    depths[i] = z;

    if (du_dpcs != nullptr)
    {
        // backward.pdf (B.1.2)
        du_dpcs[i * 6 + 0] = focal_x * z_inv;
        du_dpcs[i * 6 + 2] = -x_focal_x * z2_inv;
        du_dpcs[i * 6 + 4] = focal_y * z_inv;
        du_dpcs[i * 6 + 5] = -y_focal_y * z2_inv;
    }
}


__global__ void sh2Color_2nd(
  int32_t gs_num,
  const float *__restrict__ shs,
  const float3 *__restrict__ pws,
  const float3 *__restrict__ twc,
  float *__restrict__ colors,
  float *__restrict__ dcolor_dshs,
  float *__restrict__ dcolor_dpws)
{ 
  int splat_dim = 3;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= gs_num)
    return;
  
  float dc_dsh4, dc_dsh5, dc_dsh6, dc_dsh7, dc_dsh8;
  
  float d0, d1, d2;
  float normd_inv;
  float x, y, z;
  float xx, yy, zz, xy, xz, yz;
  
  float color[MAX_SPLAT_DIM];
  for (int k = 0; k < splat_dim; ++k) {
    color[k] = 0.f;
  }
  
  // Pointer to this Gaussian's SH coeffs
  // For 2nd order only: sh_dim3 = 5 (l=2 has 5 basis functions)
  const int sh_dim3 = 5;
  const float* sh_base = shs + i * sh_dim3 * splat_dim;
  
  // Level 2 only (indices 0-4 for the 5 basis functions of l=2)
  const float* sh4 = sh_base + 0*splat_dim;  // m=-2
  const float* sh5 = sh_base + 1*splat_dim;  // m=-1
  const float* sh6 = sh_base + 2*splat_dim;  // m=0
  const float* sh7 = sh_base + 3*splat_dim;  // m=1
  const float* sh8 = sh_base + 4*splat_dim;  // m=2
  
  // Compute direction vector
  float3 d = pws[i] - twc[0];
  d0 = d.x;
  d1 = d.y;
  d2 = d.z;
  normd_inv = 1.f / sqrt(d0 * d0 + d1 * d1 + d2 * d2);
  float3 dir = d * normd_inv;
  x = dir.x;
  y = dir.y;
  z = dir.z;
  
  // Precompute quadratic terms
  xx = x * x;
  yy = y * y;
  zz = z * z;
  xy = x * y;
  yz = y * z;
  xz = x * z;
  
  // 2nd order SH basis functions
  dc_dsh4 = SH_C2_0 * xy;
  dc_dsh5 = SH_C2_1 * yz;
  dc_dsh6 = SH_C2_2 * (2.0f * zz - xx - yy);
  dc_dsh7 = SH_C2_3 * xz;
  dc_dsh8 = SH_C2_4 * (xx - yy);
  
  // Accumulate contribution to color
  #pragma unroll
  for (int k = 0; k < splat_dim; ++k) {
    color[k] = dc_dsh4 * sh4[k]
    + dc_dsh5 * sh5[k]
    + dc_dsh6 * sh6[k]
    + dc_dsh7 * sh7[k]
    + dc_dsh8 * sh8[k];
  }
  
  // Write the splat_dim-channel result back to global memory
  float* color_out = colors + i*splat_dim;
  #pragma unroll
  for (int k = 0; k < splat_dim; ++k) {
    color_out[k] = color[k];
  }
  
  // Calculate Jacobians
  if (dcolor_dshs != nullptr && dcolor_dpws != nullptr)
    { 
      float dc_dr0[MAX_SPLAT_DIM];
      float dc_dr1[MAX_SPLAT_DIM];
      float dc_dr2[MAX_SPLAT_DIM];
      
      for (int k = 0; k < splat_dim; ++k) {
        dc_dr0[k] = 0.f;
        dc_dr1[k] = 0.f;
        dc_dr2[k] = 0.f;
      }
      
      // Jacobian of direction w.r.t. position
      const float normd3_inv = normd_inv * normd_inv * normd_inv;
      const float dr_dpw00 = -d0 * d0 * normd3_inv + normd_inv;
      const float dr_dpw11 = -d1 * d1 * normd3_inv + normd_inv;
      const float dr_dpw22 = -d2 * d2 * normd3_inv + normd_inv;
      const float dr_dpw01 = -d0 * d1 * normd3_inv;
      const float dr_dpw02 = -d0 * d2 * normd3_inv;
      const float dr_dpw12 = -d1 * d2 * normd3_inv;
      
      Matrix<3, 3> dr_dpw = {dr_dpw00, dr_dpw01, dr_dpw02,
        dr_dpw01, dr_dpw11, dr_dpw12,
        dr_dpw02, dr_dpw12, dr_dpw22};
      
      // Store SH gradients (5 coefficients for 2nd order)
      dcolor_dshs[sh_dim3 * i + 0] = dc_dsh4;
      dcolor_dshs[sh_dim3 * i + 1] = dc_dsh5;
      dcolor_dshs[sh_dim3 * i + 2] = dc_dsh6;
      dcolor_dshs[sh_dim3 * i + 3] = dc_dsh7;
      dcolor_dshs[sh_dim3 * i + 4] = dc_dsh8;
      
      // Directional derivatives for 2nd order SH
      #pragma unroll
      for (int k = 0; k < splat_dim; ++k) {
        dc_dr0[k] = SH_C2_0 * y * sh4[k]
        - SH_C2_2 * 2.0f * x * sh6[k]
        + SH_C2_3 * z * sh7[k]
        + SH_C2_4 * 2.0f * x * sh8[k];
        
        dc_dr1[k] = SH_C2_0 * x * sh4[k]
        + SH_C2_1 * z * sh5[k]
        - SH_C2_2 * 2.0f * y * sh6[k]
        - SH_C2_4 * 2.0f * y * sh8[k];
        
        dc_dr2[k] = SH_C2_1 * y * sh5[k]
        + SH_C2_2 * 4.0f * z * sh6[k]
        + SH_C2_3 * x * sh7[k];
      }
      
      // Chain rule: dcolor/dpos = dcolor/ddir · ddir/dpos
      Matrix<MAX_SPLAT_DIM, 3> dc_dpw;
      for (int k = 0; k < splat_dim; ++k) {
        dc_dpw(k, 0) = dc_dr0[k] * dr_dpw(0, 0) + dc_dr1[k] * dr_dpw(1, 0) + dc_dr2[k] * dr_dpw(2, 0);
        dc_dpw(k, 1) = dc_dr0[k] * dr_dpw(0, 1) + dc_dr1[k] * dr_dpw(1, 1) + dc_dr2[k] * dr_dpw(2, 1);
        dc_dpw(k, 2) = dc_dr0[k] * dr_dpw(0, 2) + dc_dr1[k] * dr_dpw(1, 2) + dc_dr2[k] * dr_dpw(2, 2);
      }
      
      // Write back to flat buffer: dcolor_dpws has shape (N, splat_dim, 3)
      const int offset = i * splat_dim * 3;
      for (int k = 0; k < splat_dim; ++k) {
        for (int j = 0; j < 3; ++j) {
          dcolor_dpws[offset + k * 3 + j] = dc_dpw(k, j);
        }
      }
    }
}

__global__ void __launch_bounds__(BLOCK *BLOCK)
    drawB(
      const int width, 
      const int height,
      const int splat_dim,
      const int2 *__restrict__ patch_range_per_tile,
      const int *__restrict__ gsid_per_patch,
      const float2 *__restrict__ us,
      const float3 *__restrict__ cinv2ds,
      const float *__restrict__ alphas,
      const float *__restrict__ weights_lums,
      const float *__restrict__ final_tau,
      const int *__restrict__ contrib,
      const float *__restrict__ dloss_dgammas,
      float2 *__restrict__ dloss_dus,
      float3 *__restrict__ dloss_dcinv2ds,
      float *__restrict__ dloss_dalphas,
      float *__restrict__ dloss_dweights_lums)
    {
      //int splat_dim = 3;
      /*
      More details are discussed in section 5 of the backward.pdf
      */
      const uint2 tile = {blockIdx.x, blockIdx.y};
      const uint2 pix = {tile.x * BLOCK + threadIdx.x,
        tile.y * BLOCK + threadIdx.y};
      
      const int tile_idx = tile.y * gridDim.x + tile.x;
      const uint32_t pix_idx = width * pix.y + pix.x;
      
      const bool inside = pix.x < width && pix.y < height;
      const int2 range = patch_range_per_tile[tile_idx];
      
      const int gs_num = range.y - range.x;
      
      // not patch for this tile.
      if (gs_num == 0)
        return;
      
      bool thread_is_finished = !inside;
      
      __shared__ float2 shared_pos2d[BLOCK_SIZE];
      __shared__ float3 shared_cinv2d[BLOCK_SIZE];
      __shared__ float shared_alpha[BLOCK_SIZE];
      __shared__ float shared_weight_lum[BLOCK_SIZE * MAX_SPLAT_DIM]; // 6 floats per Gaussian
      __shared__ int shared_gsid[BLOCK_SIZE];
      
      float gamma_cur2last[MAX_SPLAT_DIM];
      float dloss_dgamma[MAX_SPLAT_DIM];
      
      for (int k = 0; k < splat_dim; ++k) {
        gamma_cur2last[k] = 0.f;
      }
      
      for (int k = 0; k < splat_dim; ++k) {
        dloss_dgamma[k] = 0.f;
      }
      
      float tau = 0;
      int cont = 0;
      if (inside)
        {
          for (int k = 0; k < splat_dim; ++k) {
            dloss_dgamma[k] = dloss_dgammas[k * height * width + pix_idx];
          }
          
          tau = final_tau[pix_idx];
          cont = contrib[pix_idx];
        }
      
      for (int i = 0; i < gs_num; i++)
        {
          int finished_thread_num = __syncthreads_count(thread_is_finished);
          
          if (finished_thread_num == BLOCK_SIZE)
            break;
          
          int j = i % BLOCK_SIZE;
          
          if (j == 0)
            {
              // fetch 2d gaussian data to share memory
              // fetch to shared memory by backward order
              fetch2shared(i / BLOCK_SIZE,
                true,
                range,
                gsid_per_patch,
                us,
                cinv2ds,
                alphas,
                splat_dim,
                weights_lums,
                shared_pos2d,
                shared_cinv2d,
                shared_alpha,
                shared_weight_lum,
                shared_gsid);
              __syncthreads();
            }
          
          // Because we fetch data backwards, we skip the last CONT Gaussian data
          if (i < gs_num - cont)
            continue;
          
          const float2 u = shared_pos2d[j];
          const float3 cinv2d = shared_cinv2d[j];
          const float alpha = shared_alpha[j];
          float* wl = &shared_weight_lum[j * splat_dim]; // 6 floats for Gaussian j
          const int gs_id = shared_gsid[j];
          const float2 d = u - pix;
          
          // forward.pdf (eq.F.5.1)
          const float maha_dist = max(0.0f, mahaSqDist(cinv2d, d));
          const float g = exp(-0.5f * maha_dist);
          const float alpha_prime = min(0.99f, alpha * g);
          
          if (alpha_prime < 0.002f)
            continue;
          // forward.pdf (eq.F.5.2)
          tau = tau / (1.f - alpha_prime);
          
          // backward.pdf (eq.B.5a)
          float dgamma_dalphaprime[MAX_SPLAT_DIM];
          #pragma unroll
          for (int k = 0; k < splat_dim; ++k) {
            dgamma_dalphaprime[k] = tau * (wl[k] - gamma_cur2last[k]);
          }

          // backward.pdf (eq.B.5.1a)
          const float dalphaprime_dalpha = g;
          
          // dot product: dloss/dalphaprime = sum over 6 channels
          float dloss_dalphaprime = 0.0f;
          #pragma unroll
          for (int k = 0; k < splat_dim; ++k) {
            dloss_dalphaprime += dloss_dgamma[k] * dgamma_dalphaprime[k];
          }
          
          // chain rule
          const float dloss_dalpha = dloss_dalphaprime * dalphaprime_dalpha;
          atomicAdd(&dloss_dalphas[gs_id], dloss_dalpha);
          
          // backward.pdf (eq.B.5b)
          const float dgamma_dweight = alpha_prime * tau;
          // dloss_dgamma is already float[6] from before
          float dloss_dweight[MAX_SPLAT_DIM];
          #pragma unroll
          for (int k = 0; k < splat_dim; ++k) {
            dloss_dweight[k] = dloss_dgamma[k] * dgamma_dweight;
            atomicAdd(&dloss_dweights_lums[gs_id * splat_dim + k], dloss_dweight[k]);
          }
          
          // backward.pdf (eq.B.5.2b)
          float2 dalphaprime_du = {(-cinv2d.x*d.x - cinv2d.y*d.y) * alpha_prime, 
            (-cinv2d.y*d.x - cinv2d.z*d.y) * alpha_prime};
          float2 dloss_du = dloss_dalphaprime * dalphaprime_du;
          atomicAdd(&dloss_dus[gs_id].x, dloss_du.x);
          atomicAdd(&dloss_dus[gs_id].y, dloss_du.y);
          
          // backward.pdf (eq.B.5.2c)
          float3 dalphaprime_dcinv2d = {-0.5f * alpha_prime * (d.x * d.x),
            -1.0f * alpha_prime * (d.x * d.y),
            -0.5f * alpha_prime * (d.y * d.y)};
          float3 dloss_dcinv2d = dloss_dalphaprime * dalphaprime_dcinv2d;
          atomicAdd(&dloss_dcinv2ds[gs_id].x, dloss_dcinv2d.x);
          atomicAdd(&dloss_dcinv2ds[gs_id].y, dloss_dcinv2d.y);
          atomicAdd(&dloss_dcinv2ds[gs_id].z, dloss_dcinv2d.z);
          
          // save gamma_cur2last for next step.
          #pragma unroll
          for (int k = 0; k < splat_dim; ++k) {
            gamma_cur2last[k] = alpha_prime * wl[k] + (1.0f - alpha_prime) * gamma_cur2last[k];
          }
    }
}