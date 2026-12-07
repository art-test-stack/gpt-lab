#include <cmath>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "flash_fwd_launch_template.h"

at::Tensor shared_flash(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor prompts,
                        at::Tensor answers, int stock_width, double scale, int window) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(2) == 64);
    TORCH_CHECK(k.sizes() == v.sizes() && k.dim() == 3 && k.size(0) == q.size(0) && k.size(2) == 64);
    TORCH_CHECK(k.size(1) && q.size(1) % k.size(1) == 0);
    TORCH_CHECK(prompts.dim() == 2 && prompts.size(1) == 2 && prompts.scalar_type() == at::kInt);
    TORCH_CHECK(answers.dim() == 2 && answers.size(1) == 4 && answers.scalar_type() == at::kInt);
    for (const auto& tensor : {q, k, v, prompts, answers}) {
        TORCH_CHECK(tensor.is_contiguous() && tensor.device() == q.device());
    }
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type());
    TORCH_CHECK(answers.size(0) > 0 && stock_width > 1 && window >= -1);
    c10::cuda::CUDAGuard guard(q.device());
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(properties->major == 9 && properties->minor == 0, "Expected a Hopper CUDA device");

    auto out = at::zeros_like(q);
    auto lse = at::empty({answers.size(0), q.size(1), stock_width}, q.options().dtype(at::kFloat));
    FLASH_NAMESPACE::Flash_fwd_params p{};
    p.core_answers = answers.data_ptr<int>();
    p.core_prompts = prompts.data_ptr<int>();
    p.q_ptr = q.data_ptr();
    p.k_ptr = k.data_ptr();
    p.v_ptr = v.data_ptr();
    p.o_ptr = out.data_ptr();
    p.softmax_lse_ptr = lse.data_ptr();
    p.b = answers.size(0);
    p.h = q.size(1);
    p.h_k = k.size(1);
    p.h_h_k_ratio = p.h / p.h_k;
    p.q_row_stride = p.o_row_stride = q.stride(0);
    p.k_row_stride = p.v_row_stride = k.stride(0);
    p.q_head_stride = p.o_head_stride = p.k_head_stride = p.v_head_stride = 64;
    p.d = p.d_rounded = 64;
    p.seqlen_q = p.seqlen_k = stock_width;
    p.seqlen_q_rounded = p.seqlen_k_rounded = (stock_width + 127) / 128 * 128;
    p.scale_softmax = p.scale_softmax_rp_dropout = scale;
    p.scale_softmax_log2 = static_cast<float>(scale) * M_LOG2E;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.is_bf16 = true;
    p.is_causal = window < 0 || window >= stock_width;
    p.window_size_left = p.is_causal ? stock_width : window;
    p.window_size_right = 0;
    p.num_splits = 1;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    using Traits = Flash_fwd_kernel_traits<64, 128, 128, 4, false, false,
                                                          cutlass::bfloat16_t>;
    if (p.is_causal) {
        FLASH_NAMESPACE::run_flash_fwd<Traits, false, true>(p, stream);
    } else {
        FLASH_NAMESPACE::run_flash_fwd<Traits, false, false>(p, stream);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &shared_flash);
}
