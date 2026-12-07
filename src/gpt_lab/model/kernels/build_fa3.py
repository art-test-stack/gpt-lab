"""Compile the shared-K/V FA3 extension for Hopper SM90a."""
import os
from pathlib import Path
import shutil
import subprocess

from .stock_patch import replace_once, sources


SOURCE = "71242fd3e91e5b51a70b75d7b8f418e25d881336"
CUTLASS = "b995f933179c22d3fe0d871c3a53d11e4681950f"  # v4.0.0
HERE = Path(__file__).resolve().parent


def patched_headers(source):
    kernel = (source / "flash_fwd_kernel_sm90.h").read_text()
    kernel = replace_once(kernel, "class FlashAttnFwdSm90 {", "class SharedFlashAttnFwdSm90 {")
    kernel = replace_once(kernel, "        TileSchedulerParams scheduler{};",
                          "        TileSchedulerParams scheduler{};\n        int logical_seqlen_k;")
    kernel = replace_once(kernel, "TileScheduler::to_underlying_arguments(args.scheduler)\n",
                          "TileScheduler::to_underlying_arguments(args.scheduler),\n            args.scheduler.seqlen_k\n")
    padded_length = ("!params.mainloop.ptr_pagetable ? size<0>(params.mainloop.shape_K) : "
                     "size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable)")
    assert kernel.count(padded_length) == 2, "expected matching producer and consumer length sites"
    kernel = kernel.replace(padded_length, "params.logical_seqlen_k")
    launch = (source / "flash_fwd_launch_template.h").read_text()
    launch = replace_once(launch, "flash::FlashAttnFwdSm90<", "flash::SharedFlashAttnFwdSm90<")
    launch = replace_once(launch, "params.seqlen_k / params.page_size",
                          "cute::ceil_div(params.seqlen_k, params.page_size)")
    return {"flash_fwd_kernel_sm90.h": kernel, "flash_fwd_launch_template.h": launch}


def build(cache):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    assert torch.__version__ == "2.11.0+cu128" and torch.version.cuda == "12.8" and CUDA_HOME is not None
    if shutil.which("ninja") is None:
        raise RuntimeError("Ninja is required on PATH to build the FA3 preflight extension")
    nvcc = subprocess.check_output([str(Path(CUDA_HOME) / "bin/nvcc"), "--version"], text=True)
    assert "release 12.8" in nvcc
    cache.mkdir(parents=True, exist_ok=True)
    source = sources(cache, "huggingface/kernels-community", SOURCE) / "flash-attn3/src/flash-attn"
    cutlass = sources(cache, "NVIDIA/cutlass", CUTLASS)
    overlay = cache / "shared-fa3"
    overlay.mkdir(exist_ok=True)
    for name, text in patched_headers(source).items():
        (overlay / name).write_text(text)
    os.environ.setdefault("MAX_JOBS", "2")
    return load(name="gptlab_core_shared_fa3", sources=[str(HERE / "shared_fa3.cu")],
                extra_include_paths=[str(overlay), str(source), str(cutlass / "include")],
                extra_cuda_cflags=["-O3", "--use_fast_math", "--expt-relaxed-constexpr", "--expt-extended-lambda",
                                   "-gencode=arch=compute_90a,code=sm_90a",
                                   "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED", "-DCUTLASS_ENABLE_GDC_FOR_SM90",
                                   "-DCUTLASS_DEBUG_TRACE_LEVEL=0", "-DNDEBUG"],
                build_directory=str(overlay), verbose=True)
