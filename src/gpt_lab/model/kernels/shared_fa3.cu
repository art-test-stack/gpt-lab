#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "flash_fwd_launch_template.h"

// Prototype dispatch for the recorded nonsplit, unpacked, BF16 d=64 Sm90 kernel.
at::Tensor shared_fa3_forward(at::Tensor q, at::Tensor k, at::Tensor v, int shared_tiles,
                             float scale, int window) {
    constexpr int tile = 128;
    constexpr int dim = 64;
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.size(3) == dim && q.scalar_type() == at::kBFloat16);
    TORCH_CHECK(k.dim() == 4 && k.sizes() == v.sizes() && k.size(1) == tile && k.size(3) == dim);
    TORCH_CHECK(k.size(2) > 0 && q.size(2) > 0 && q.size(2) % k.size(2) == 0);
    for (const auto& t : {q, k, v}) {
        TORCH_CHECK(t.is_contiguous() && t.device() == q.device() && t.scalar_type() == q.scalar_type());
    }
    TORCH_CHECK(q.size(0) > 0 && q.size(1) > 1 && q.size(1) <= 2048 && window >= -1);
    const int width = q.size(1);
    const int tiles = (width + tile - 1) / tile;
    TORCH_CHECK(shared_tiles >= 0 && shared_tiles < tiles);
    TORCH_CHECK(k.size(0) == shared_tiles + q.size(0) * (tiles - shared_tiles));
    c10::cuda::CUDAGuard guard(q.device());
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(properties->major == 9 && properties->minor == 0, "Hopper is required");

    // A tile table cannot address memory beyond the validated page buffer.
    const auto int_options = q.options().dtype(at::kInt);
    auto shared = at::arange(shared_tiles, int_options).expand({q.size(0), shared_tiles});
    auto private_tiles = at::arange(shared_tiles, k.size(0), int_options).view({q.size(0), tiles - shared_tiles});
    auto table = at::cat({shared, private_tiles}, 1);
    auto out = at::empty_like(q);
    auto lse = at::empty({q.size(0), q.size(2), width}, q.options().dtype(at::kFloat));
    auto semaphore = at::zeros({1}, int_options);

    Flash_fwd_params p{};
    p.q_ptr = q.data_ptr();
    p.k_ptr = k.data_ptr();
    p.v_ptr = v.data_ptr();
    p.o_ptr = out.data_ptr();
    p.softmax_lse_ptr = lse.data_ptr();
    p.tile_count_semaphore = semaphore.data_ptr<int>();
    p.page_table = table.data_ptr<int>();
    p.page_table_batch_stride = table.stride(0);
    p.page_size = tile;
    p.num_pages = k.size(0);
    p.pagedkv_tma = true;
    p.q_batch_stride = q.stride(0);
    p.q_row_stride = q.stride(1);
    p.q_head_stride = q.stride(2);
    p.k_batch_stride = k.stride(0);
    p.k_row_stride = k.stride(1);
    p.k_head_stride = k.stride(2);
    p.v_batch_stride = v.stride(0);
    p.v_row_stride = v.stride(1);
    p.v_head_stride = v.stride(2);
    p.v_dim_stride = 1;
    p.o_batch_stride = out.stride(0);
    p.o_row_stride = out.stride(1);
    p.o_head_stride = out.stride(2);
    p.b = p.b_k = q.size(0);
    p.h = q.size(2);
    p.h_k = k.size(2);
    p.seqlen_q = p.seqlen_k = width;
    p.seqlen_q_rounded = p.seqlen_k_rounded = tiles * tile;
    p.total_q = p.total_k = q.size(0) * width;
    p.d = p.d_rounded = p.dv = p.dv_rounded = dim;
    p.scale_softmax = scale;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.is_bf16 = true;
    p.is_causal = window < 0 || window >= width - 1;
    p.is_local = !p.is_causal;
    p.window_size_left = p.is_causal ? width - 1 : window;
    p.window_size_right = 0;
    p.num_splits = 1;
    p.arch = 90;
    p.num_sm = properties->multiProcessorCount;
    using BF16 = cutlass::bfloat16_t;
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (p.is_causal) {
        run_flash_fwd<90, dim, dim, 1, BF16, BF16,
                      true, false, false, false, false, false, false, false, false, false>(p, stream);
    } else {
        run_flash_fwd<90, dim, dim, 1, BF16, BF16,
                      false, true, false, false, false, false, false, false, false, false>(p, stream);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &shared_fa3_forward);
}
