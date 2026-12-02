"""Build the pinned Stock FlashAttention variant on a matching CUDA machine."""
import math
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from stock_patch import adapt_kernel, adapt_params


FA2 = "e2743ab5b3803bb672b16437ba98a3b1d4576c50"
CUTLASS = "7127592069c2fe01b041e174ba4345ef9b279671"
HERE = Path(__file__).resolve().parent


def stock_splits(options, heads, width, sms):
    # PyTorch 2.11 flash_api.cpp uses 64-row Q blocks and 256-key blocks for this heuristic.
    work = options * heads * math.ceil(width / 64)
    sms *= 2
    blocks = math.ceil(width / 256)
    if work >= 0.8 * sms or blocks == 1:
        return 1
    eligible = [i for i in range(1, min(blocks, sms, 128) + 1)
                if i == 1 or math.ceil(blocks / i) != math.ceil(blocks / (i - 1))]
    best = max((work * i / sms) / math.ceil(work * i / sms) for i in eligible)
    return next(i for i in eligible if (work * i / sms) / math.ceil(work * i / sms) >= 0.85 * best)


def sources(cache, repo, revision):
    folder = cache / (repo.split("/")[-1] + "-" + revision)
    if not folder.is_dir():
        with TemporaryDirectory(dir=cache) as tmp:
            tar_path = Path(tmp) / "source.tar.gz"
            urlretrieve(f"https://codeload.github.com/{repo}/tar.gz/{revision}", tar_path)
            with tarfile.open(tar_path) as bundle:
                bundle.extractall(tmp, filter="data")
            (Path(tmp) / folder.name).rename(folder)
    return folder


def build(cache, device):
    import torch

    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return None, "requires sm90 CUDA"
    if torch.__version__.split("+")[0] != "2.11.0" or torch.version.cuda != "12.8":
        return None, "requires PyTorch 2.11.0 with CUDA 12.8"
    from torch.utils.cpp_extension import CUDA_HOME, load

    if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
        return None, "CUDA 12.8 development toolkit is unavailable"
    if shutil.which("ninja") is None:
        return None, "Ninja is unavailable"
    version = subprocess.check_output([str(Path(CUDA_HOME) / "bin/nvcc"), "--version"], text=True)
    if "release 12.8" not in version:
        return None, "nvcc does not match the pinned CUDA 12.8 build"
    cache.mkdir(parents=True, exist_ok=True)
    upstream = sources(cache, "Dao-AILab/flash-attention", FA2) / "csrc/flash_attn/src"
    cutlass = sources(cache, "NVIDIA/cutlass", CUTLASS)
    include = cache / "shared-fa2-include"
    include.mkdir(exist_ok=True)
    for path in upstream.iterdir():
        if path.suffix in (".h", ".cuh"):
            text = path.read_text()
            if path.name == "flash_fwd_kernel.h":
                text = adapt_kernel(text)
            elif path.name == "flash.h":
                text = adapt_params(text)
            (include / path.name).write_text(text)
    os.environ.setdefault("MAX_JOBS", "2")
    build_dir = cache / "extension"
    build_dir.mkdir(exist_ok=True)
    module = load(
        name="gptlab_core_h100_fa2", sources=[str(HERE / "kernel.cu")],
        extra_include_paths=[str(HERE), str(include), str(cutlass / "include")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "--expt-relaxed-constexpr",
                           "--expt-extended-lambda", "-gencode=arch=compute_90,code=sm_90",
                           "-DFLASH_NAMESPACE=gptlab_core_fa2",
                           "-DFLASHATTENTION_DISABLE_DROPOUT", "-DFLASHATTENTION_DISABLE_ALIBI",
                           "-DFLASHATTENTION_DISABLE_SOFTCAP", "-DFLASHATTENTION_DISABLE_UNEVEN_K"],
        build_directory=str(build_dir), verbose=True,
    )
    return module, None
