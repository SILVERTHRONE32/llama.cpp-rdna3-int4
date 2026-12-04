#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Decode / speculative-verify (<= 8 tokens) conv cluster of a GDN layer in one kernel:  GET_ROWS(conv state) + CONCAT(state, qkv^T) + CPY x n
// (windows of the concat result -> one cache slot each) + SSM_CONV + SILU.  One thread per channel; the new states are written after the
// thread has read its three old values.
// ---------------------------------------------------------------------------------------------------------------------------------
struct conv_cluster_outs { float * dst[4]; int64_t seq_stride[4]; int start[4]; int n; };

static __global__ void __launch_bounds__(128) conv_cluster_f32(
        const float * __restrict__ state_base, const int32_t * __restrict__ ids, const int64_t state_row_stride,
        const char * __restrict__ qkv, const int64_t qkv_nb0, const int64_t qkv_nb1, const int64_t qkv_nb2,
        const float * __restrict__ w, const int64_t w_stride,
        float * __restrict__ out, const int64_t out_nb1, const int64_t out_nb2,
        const conv_cluster_outs outs, const int C, const int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, seq = blockIdx.y;
    if (c >= C) { return; }
    const float * st = state_base + (int64_t) ids[seq] * state_row_stride + (int64_t) c * 3;
    float x[3 + 8];
    x[0] = st[0]; x[1] = st[1]; x[2] = st[2];
    for (int t = 0; t < T; t++) { x[3 + t] = *(const float *) (qkv + seq * qkv_nb2 + t * qkv_nb0 + (int64_t) c * qkv_nb1); }
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { wv[j] = w[(int64_t) c * w_stride + j]; }
    for (int t = 0; t < T; t++) {
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) { sumf += x[t + j] * wv[j]; }
        out[seq * out_nb2 + t * out_nb1 + c] = ggml_cuda_op_silu_single(sumf);
    }
    for (int o = 0; o < outs.n; o++) {
        float * ns = outs.dst[o] + seq * outs.seq_stride[o] + (int64_t) c * 3;
        ns[0] = x[outs.start[o]]; ns[1] = x[outs.start[o] + 1]; ns[2] = x[outs.start[o] + 2];
    }
}

void ggml_cuda_op_conv_cluster(ggml_backend_cuda_context & ctx, const ggml_tensor * gather, const ggml_tensor * concat, const ggml_tensor * const * cpys, int n_cpy,
                               const ggml_tensor * conv, const ggml_tensor * silu) {
    const ggml_tensor * qkv = concat->src[1];            // transposed view: element (t, c) at t * nb0 + c * nb1
    const ggml_tensor * wt  = conv->src[1];
    const int C = (int) conv->src[0]->ne[1], T = (int) (conv->src[0]->ne[0] - 3), nseq = (int) conv->src[0]->ne[2];
    GGML_ASSERT(T >= 1 && T <= 8 && conv->src[0]->ne[0] == T + 3 && wt->ne[0] == 4 && qkv->type == GGML_TYPE_F32 && silu->type == GGML_TYPE_F32 && n_cpy >= 1 && n_cpy <= 4);
    const int64_t out_nb1 = silu->nb[1] / sizeof(float), out_nb2 = silu->nb[2] / sizeof(float);
    conv_cluster_outs outs{};
    outs.n = n_cpy;
    for (int o = 0; o < n_cpy; o++) {
        outs.dst[o] = (float *) cpys[o]->src[1]->data;
        outs.seq_stride[o] = cpys[o]->src[1]->ne[1] > 1 ? (int64_t) (cpys[o]->src[1]->nb[1] / sizeof(float)) : 0;
        outs.start[o] = (int) (cpys[o]->src[0]->view_offs / sizeof(float));
        GGML_ASSERT(outs.start[o] >= 0 && outs.start[o] + 3 <= T + 3);
    }
    conv_cluster_f32<<<dim3((C + 127) / 128, nseq), 128, 0, ctx.stream()>>>(
        (const float *) gather->src[0]->data, (const int32_t *) gather->src[1]->data, (int64_t) (gather->src[0]->nb[1] / sizeof(float)),
        (const char *) qkv->data, (int64_t) qkv->nb[0], (int64_t) qkv->nb[1], (int64_t) qkv->nb[2],
        (const float *) wt->data, (int64_t) (wt->nb[1] / sizeof(float)),
        (float *) silu->data, out_nb1, out_nb2, outs, C, T);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_conv_fold_args(const ggml_tensor * gather, const ggml_tensor * concat, const ggml_tensor * const * cpys, int n_cpy,
                              const ggml_tensor * conv, const ggml_tensor * silu, ggml_cuda_conv_fold * f) {
    const ggml_tensor * wt = conv->src[1];
    const int T = (int) (conv->src[0]->ne[0] - 3), nseq = (int) conv->src[0]->ne[2];
    if (T != 1 || nseq != 1 || n_cpy < 1 || n_cpy > 4 || wt->ne[0] != 4 || concat->src[1]->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) { return false; }
    f->state_base = (const float *) gather->src[0]->data; f->ids = (const int32_t *) gather->src[1]->data;
    f->state_row_stride = (int64_t) (gather->src[0]->nb[1] / sizeof(float));
    f->w = (const float *) wt->data; f->w_stride = (int64_t) (wt->nb[1] / sizeof(float)); f->out = (float *) silu->data; f->n = n_cpy;
    for (int o = 0; o < n_cpy; o++) {
        f->dst[o] = (float *) cpys[o]->src[1]->data;
        f->start[o] = (int) (cpys[o]->src[0]->view_offs / sizeof(float));
        if (f->start[o] < 0 || f->start[o] + 3 > T + 3) { return false; }
    }
    return true;
}
