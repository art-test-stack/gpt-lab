"""Stage a prebuilt Hopper kernel for the Hugging Face Kernel Hub.

From a GPT-Lab checkout, run:
  python -m gpt_lab.model.kernels.package_fa3 --output /tmp/fa3-hub
  kernel-builder upload /tmp/fa3-hub --repo-id OWNER/flash-attention-3-with-multiple-cached-answers

Use --binary with a shared library already built from these sources. Put the
CUDA toolkit's cuobjdump on PATH. The target is CPython 3.12, Linux x86-64,
Torch 2.11.0+cu128 with CXX11 ABI and SM90a.
"""
import argparse
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path
import platform
import re
from shlex import quote
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from kernels._rust import Digest, DigestAlgorithm, Metadata
import torch

from .build_fa3 import CUTLASS, SOURCE, build


NAME = "flash-attention-3-with-multiple-cached-answers"
VARIANT = "torch211-cxx11-cu128-x86_64-linux"
FLASH_REV = "0816ef12f424c6ec94b057a72c275b14f6e6edb2"  # port-provenance.json in SOURCE
LOADER = '''import sys
import torch

if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
    raise ImportError("This pybind extension requires CPython 3.12")
if torch.__version__ != "2.11.0+cu128" or not torch.compiled_with_cxx11_abi():
    raise ImportError("This build requires Torch 2.11.0+cu128 with the CXX11 ABI")
from .gptlab_core_shared_fa3 import forward

__all__ = ["forward"]
'''


def package(binary, output):
    if output.exists():
        raise FileExistsError(f"Choose a new staging directory: {output}")
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", binary], text=True)
    if " PyInit_gptlab_core_shared_fa3\n" not in symbols:
        raise ValueError("Expected a #63 pybind extension exporting PyInit_gptlab_core_shared_fa3")
    cubins = subprocess.check_output(["cuobjdump", "--list-elf", binary], text=True).splitlines()
    if not cubins or not all(line.endswith(".sm_90a.cubin") for line in cubins):
        raise ValueError(f"Expected SM90a GPU code, got {cubins}")
    elf = subprocess.check_output(["readelf", "--version-info", binary], text=True)
    runtime = []
    for library in ("GLIBC", "GLIBCXX", "CXXABI"):
        versions = re.findall(rf"\b{library}_([0-9.]+)\b", elf)
        runtime.append(f"{library} {max(versions, key=lambda s: tuple(map(int, s.split('.'))))}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        repo = Path(staging) / "repo"
        variant = repo / "build" / VARIANT
        variant.mkdir(parents=True)
        shutil.copyfile(binary, variant / "gptlab_core_shared_fa3.so")
        (variant / "__init__.py").write_text(LOADER)
        license_text = distribution("gpt-lab").read_text("licenses/LICENSE")
        if license_text is None:  # Editable source checkout with egg-info rather than wheel metadata.
            license_text = (Path(__file__).resolve().parents[4] / "LICENSE").read_text()
        (variant / "LICENSE-GPT-Lab").write_text(license_text)
        for filename, upstream in {
            "LICENSE-FlashAttention": f"Dao-AILab/flash-attention/{FLASH_REV}/LICENSE",
            "AUTHORS-FlashAttention": f"Dao-AILab/flash-attention/{FLASH_REV}/AUTHORS",
            "LICENSE-CUTLASS": f"NVIDIA/cutlass/{CUTLASS}/LICENSE.txt",
        }.items():
            with urlopen(f"https://raw.githubusercontent.com/{upstream}", timeout=30) as response:
                (variant / filename).write_bytes(response.read())
        (variant / "NOTICE").write_text(
            "GPT-Lab shared-K/V changes to the FlashAttention 3 Hopper implementation.\n"
            "Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.\n"
            f"FlashAttention port {SOURCE}, upstream {FLASH_REV}, CUTLASS {CUTLASS}.\n"
        )

        digest = Digest.hash_variant(DigestAlgorithm.SHA256, variant)
        build_id = sha256(json.dumps(digest.files, sort_keys=True).encode()).hexdigest()[:16]
        metadata = {
            "name": NAME, "id": f"_gptlab_shared_fa3_{build_id}", "version": 1,
            "license": "MIT AND BSD-3-Clause", "python-depends": [], "kernels-minver": "0.18.3",
            "backend": {"type": "cuda", "archs": ["9.0a"]},
            "digest": {"algorithm": "sha256", "files": digest.files},
        }
        manifest = variant / "metadata.json"
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        Metadata.read_from_file(manifest).digest.validate(Digest.hash_variant(DigestAlgorithm.SHA256, variant))
        (repo / "build" / "CARD.md").write_text(
            "# FlashAttention 3 with multiple cached answers\n\n"
            "GPT-Lab's experimental BF16, head-dimension-64 shared-K/V forward for Hopper SM90a. "
            "This pybind build targets CPython 3.12, Linux x86-64, and PyTorch 2.11.0+cu128.\n\n"
            f"Linked runtime symbol versions: {', '.join(runtime)}.\n\n"
            f"FlashAttention port [sources](https://github.com/huggingface/kernels-community/tree/{SOURCE}/flash-attn3). "
            f"CUTLASS [sources](https://github.com/NVIDIA/cutlass/tree/{CUTLASS}).\n"
        )
        check = ('from kernels import get_local_kernel; from pathlib import Path; import sys; '
                 'assert callable(get_local_kernel(Path(sys.argv[1]), backend="cuda").forward)')
        if torch.__version__ == "2.11.0+cu128" and platform.machine() == "x86_64" and sys.platform == "linux":
            subprocess.run([sys.executable, "-B", "-c", check, repo], check=True)
            print("Validated local kernel import and forward export.")
        else:
            print("Validated metadata and file digests. Verify the native import on the target runtime:")
            print(f"python -B -c {quote(check)} {quote(str(output))}")
        repo.rename(output)
    print(f"Staged {output / 'build' / VARIANT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="New local Kernel Hub staging directory")
    parser.add_argument("--cache", type=Path, default=Path(".tmp/codex/fa3-build"), help="Compilation/source cache")
    parser.add_argument("--binary", type=Path, help="Existing CPython 3.12, SM90a build of this extension")
    args = parser.parse_args()
    binary = args.binary if args.binary is not None else Path(build(args.cache).__file__)
    package(binary, args.output.resolve())


if __name__ == "__main__":
    main()
