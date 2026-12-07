"""Adapt the pinned FA2 dense forward without changing its MMA or softmax."""
import re
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def adapt_kernel(source):
    marker = "template<typename Kernel_traits, bool Is_dropout, bool Is_causal"
    start = source.index(marker)
    stop = source.index("inline __device__ void compute_attn_1rowblock_splitkv")
    dense = source[start:stop]
    dense = replace_once(
        dense,
        "constexpr int kNWarps = Kernel_traits::kNWarps;",
        """constexpr int kNWarps = Kernel_traits::kNWarps;
    const int* answer = params.core_answers + 4 * bidb;
    const int* prompt = params.core_prompts + 2 * answer[0];
    if (answer[1] != 0 && (m_block + 1) * kBlockM <= prompt[1]) return;
""",
    )
    pattern = re.compile(r"FLASH_NAMESPACE::copy<[^;]*?>\(\s*gmem_tiled_copy_QKV,\s*t([QKV])g[QKV]([^,;]*?(?:\([^;]*?\))?),\s*t[QKV]s[QKV][^;]*?\);")

    def load(match):
        kind, tile = match[1], match[2]
        base = {"Q": "m_block * kBlockM", "K": "n_block * kBlockN", "V": "n_block * kBlockN"}[kind]
        if "n_block - 1" in tile:
            base = "(n_block - 1) * kBlockN"
        head = "bidh" if kind == "Q" else "bidh / params.h_h_k_ratio"
        coord = "tQcQ" if kind == "Q" else "tKVcKV"
        return (f"core_load(static_cast<const Element*>(params.{kind.lower()}_ptr), "
                f"params.{kind.lower()}_row_stride, {head} * params.{kind.lower()}_head_stride, "
                f"prompt, answer, {base}, {coord}, t{kind}s{kind});")

    dense, count = pattern.subn(load, dense)
    assert count == 7, count
    dense = replace_once(
        dense,
        """FLASH_NAMESPACE::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
        gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, binfo.actual_seqlen_q - m_block * kBlockM
    );""",
        """core_store(static_cast<Element*>(params.o_ptr), params.o_row_stride,
               bidh * params.o_head_stride, prompt, answer, m_block * kBlockM, tOcO, tOrO);""",
    )
    return source[:start] + '#include "shared_load.cuh"\n\n' + dense + source[stop:]


def adapt_params(source):
    return replace_once(
        source, "struct Flash_fwd_params : public Qkv_params {",
        """struct Flash_fwd_params : public Qkv_params {
    const int* core_answers;
    const int* core_prompts;""",
    )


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
