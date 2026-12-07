"""Compare stock Hopper FA3 to paged FA3 or single-prompt, branch-masked FA4."""
import argparse
from contextlib import ExitStack
from importlib import import_module
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

from stock_patch import replace_once


FA3 = "kernels-community/flash-attn3@60400de0ac5203ddd3cf4658a19944cbfea1d684"
SOURCE = "71242fd3e91e5b51a70b75d7b8f418e25d881336"
CUTLASS = "b995f933179c22d3fe0d871c3a53d11e4681950f"  # v4.0.0
TILE = 128
HERE = Path(__file__).resolve().parent


def sources_for_tiles(prompt, answers, stock_width):
    """Return one flat-buffer index per tile entry, or -1 for a padded key."""
    assert 0 < prompt < stock_width <= 2048 and answers
    expected = prompt
    for start, length in answers:
        assert start == expected and 0 < length <= stock_width - prompt
        expected += length
    shared = prompt // TILE
    pages = math.ceil(stock_width / TILE)
    remainder = prompt - shared * TILE
    private_width = (pages - shared) * TILE
    indices = list(range(shared * TILE))
    for start, length in answers:
        indices.extend(range(shared * TILE, prompt))
        indices.extend(range(start, start + length))
        indices.extend([-1] * (private_width - remainder - length))
    assert len(indices) == TILE * (shared + len(answers) * (pages - shared))
    return shared, indices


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


def build(cache, device):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load
    from backend import sources

    assert torch.cuda.get_device_capability(device) == (9, 0)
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


def load_model(device, cache):
    import torch
    import transformers
    from benchmark import MODEL
    from scorer import Model, Tokenizer

    assert version("transformers") == "5.6.2"
    assert version("kernels") == "0.18.3"
    from kernels import FuncRepository, LayerRepository

    def legacy_registration(constructor):
        def init(self, repo_id, *, revision=None, version=None, **kwargs):
            if revision is None and version is None:
                version = 1
            constructor(self, repo_id, revision=revision, version=version, **kwargs)
        return init

    # shortcut: only the disabled Transformers layer registry needs these defaults on the pinned stack.
    with patch.dict(os.environ, {"USE_HUB_KERNELS": "NO"}), ExitStack() as stack:
        for repository in (LayerRepository, FuncRepository):
            stack.enter_context(patch.object(repository, "__init__", legacy_registration(repository.__init__)))
        registry = import_module("transformers.integrations.hub_kernels")
    assert registry._kernels_available and not registry._kernels_enabled

    checkpoint = "HuggingFaceTB/SmolLM2-360M"
    options = dict(revision=MODEL, cache_dir=cache / "hf")
    net = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint, attn_implementation=FA3, dtype=torch.bfloat16, use_safetensors=True, **options)
    model = Model(net.to(device).eval()).eval()
    tokenizer = Tokenizer(transformers.AutoTokenizer.from_pretrained(checkpoint, **options))
    assert net.config.hidden_size // net.config.num_attention_heads == 64
    assert all(p.dtype == torch.bfloat16 for p in net.parameters())
    assert net.config._attn_implementation == FA3
    return model, tokenizer


def stock_q6(stock, prefix, model, tokenizer, cache, device):
    import torch
    from benchmark import load_fixture
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    tokens, starts, ends = load_fixture(prefix, tokenizer, cache, (6,))["6"]
    assert starts == [512] * 4 and [b - a for a, b in zip(starts, ends)] == [1] * 4
    assert all(row[:512] == tokens[0][:512] for row in tokens)
    ids = stock.stack_sequences(tokens, tokenizer.get_bos_token_id()).to(device)
    captured = []
    stock_attention = ALL_ATTENTION_FUNCTIONS[FA3]

    def capture(module, q, k, v, mask, *args, **kwargs):
        if module.layer_idx == 0:
            assert mask is None
            captured.extend(t.transpose(1, 2).contiguous() for t in (q, k, v))
        return stock_attention(module, q, k, v, mask, *args, **kwargs)

    with patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {FA3: capture}), torch.inference_mode():
        stock.forward_model(model, ids)
    assert len(captured) == 3, "the native FA3 call did not expose one layer of Q/K/V"
    return captured, starts[0], [b - a for a, b in zip(starts, ends)]


def probe(native, extension, qkv, prompt, lengths, window, device):
    import torch
    from benchmark import bitwise, kernels
    from gpt_lab.model.flash_attn import flash_attention_3_with_multiple_cached_answers

    q, stock_k, stock_v = qkv
    width = q.size(1)
    spans = [(prompt + sum(lengths[:i]), n) for i, n in enumerate(lengths)]
    shared, indices = sources_for_tiles(prompt, spans, width)
    valid_tokens = prompt + sum(lengths)

    def stock_run():
        return native(*qkv, causal=True, window_size=(window, 0))

    def package_run(keys=stock_k, values=stock_v):
        return flash_attention_3_with_multiple_cached_answers(q, keys, values, prompt, extension, (window, 0))

    reference, reference_profile = kernels(stock_run, device)
    actual, package_profile = kernels(package_run, device)
    if actual is None:
        raise RuntimeError("Package declined the shared FA3 fixture")

    prefix_mismatches = sum(int(bitwise(t[0:1, :prompt].expand_as(t[:, :prompt]), t[:, :prompt]).sum())
                            for t in qkv)

    def prepare_run(padded_width, padding):
        def compact(t):
            flat = torch.cat([t[0, :prompt], *(t[i, prompt:prompt + n] for i, n in enumerate(lengths))])
            padded = torch.nn.functional.pad(flat, (0, 0, 0, 0, 0, padded_width - valid_tokens + 1), value=padding)
            mapping = torch.tensor([valid_tokens if i < 0 else i for i in indices], device=device)
            return padded.index_select(0, mapping).view(-1, TILE, t.size(2), t.size(3))

        pages = [compact(t) for t in (stock_k, stock_v)]
        return lambda: extension.forward(q, *pages, shared, q.size(-1) ** -0.5, window)

    def compare(before, after, unaffected_only=False):
        count, first = 0, None
        for i, n in enumerate(lengths):
            extent = prompt if unaffected_only and i == 0 else prompt + n
            a, b = before[i, :extent], after[i, :extent]
            where = bitwise(a, b).reshape_as(a).nonzero()
            count += where.size(0)
            if first is None and where.size(0):
                position, head, channel = where[0].tolist()
                first = dict(answer=i, logical_position=position, head=head, channel=channel)
        return dict(mismatches=count, first=first)

    from masked_fa4 import warmed

    tight_run = prepare_run(valid_tokens, 0)
    tight, tight_profile = kernels(tight_run, device)
    wide, wide_profile = kernels(prepare_run(1024, 0), device)
    padded, _ = kernels(prepare_run(1024, 17), device)
    changed_k, changed_v = stock_k.clone(), stock_v.clone()
    changed_k[0, prompt] += 1
    changed_v[0, prompt] += 1
    mutated = package_run(changed_k, changed_v)
    stock_symbols = [s for s in reference_profile["symbols"] if "FlashAttnFwdSm90" in s]
    custom_symbols = [s for s in tight_profile["symbols"] if "SharedFlashAttnFwdSm90" in s]
    wide_symbols = [s for s in wide_profile["symbols"] if "SharedFlashAttnFwdSm90" in s]
    package_symbols = [s for s in package_profile["symbols"] if "SharedFlashAttnFwdSm90" in s]
    assert len(stock_symbols) == len(package_symbols) == len(custom_symbols) == len(wide_symbols) == 1
    matched_schedule = (package_symbols == custom_symbols == wide_symbols and
                        custom_symbols[0].replace("SharedFlashAttnFwdSm90", "FlashAttnFwdSm90") == stock_symbols[0])
    return dict(prompt=prompt, lengths=lengths, stock_width=width, window=window, shared_tiles=shared,
                package=compare(reference, actual), package_symbols=package_symbols,
                package_with_packing_wall=warmed(package_run, device, events=False),
                stock_wall=warmed(stock_run, device, events=False),
                warm=warmed(tight_run, device, events=True), warm_scope="prepacked CUDA dispatch",
                padding_scope="source buffer before gathering fixed-shape K/V pages",
                prefix_qkv_bit_mismatches=prefix_mismatches, matched_stock_schedule=matched_schedule,
                stock_symbols=stock_symbols, custom_symbols=custom_symbols,
                tight_width=valid_tokens, tight=compare(reference, tight), wide=compare(reference, wide),
                changed_padding=compare(wide, padded), changed_sibling=compare(actual, mutated, unaffected_only=True),
                mutation_changed_own_answer=not torch.equal(actual[0, prompt:prompt + lengths[0]],
                                                             mutated[0, prompt:prompt + lengths[0]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache", type=Path, required=True, help="Cache containing data/core/eval_bundle")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the attention preflight report")
    parser.add_argument("--arm", choices=("paged-fa3", "masked-fa4"), default="paged-fa3")
    parser.add_argument("--core", action="store_true", help="Audit and time the 352-example slice after FA4 isolation checks")
    args = parser.parse_args()
    if args.core and args.arm != "masked-fa4":
        parser.error("--core applies to --arm masked-fa4")
    args.cache = args.cache.resolve()
    os.environ.update(GPTLAB_CACHE_DIR=str(args.cache), DEVELOPMENT="0")

    import torch
    from benchmark import MASTER, MODEL, PREFIX, archive, core_module

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("this preflight requires CUDA on an H100")
    torch.cuda.set_device(device)
    bundle = args.cache / "data/core/eval_bundle/core.yaml"
    if not bundle.is_file():
        parser.error(f"stage the CORE bundle at {bundle.parent}")
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    checks = []
    report = dict(arm=args.arm, source=SOURCE, cutlass=CUTLASS, stock=MASTER, model=MODEL, native_fa3=FA3,
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                  fixtures=checks)

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    if torch.cuda.get_device_capability(device) != (9, 0):
        parser.error("this comparison targets Hopper SM90")
    if args.arm == "paged-fa3":
        report["status"] = "building"
        save()
        try:
            extension = build(args.cache / "core-h100-source", device)
        except Exception as error:
            report.update(status="build_failed", error=str(error))
            save()
            raise
    else:
        from masked_fa4 import MaskedFA4, probe as fa4_probe
        from importlib.metadata import packages_distributions

        report["backend"] = "FlexAttention FLASH (CuTeDSL)"
        report["flash_packages"] = {name: version(name) for name in
                                    packages_distributions().get("flash_attn", [])}
        report["status"] = "loading_fa4"
        save()
        arm = MaskedFA4()
    repo = HERE.parents[1]
    source = args.cache / "core-h100-source"
    stock = core_module("stock_core", archive(repo, source, MASTER, "src"))
    prefix = core_module("prefix_core", archive(repo, source, PREFIX, "src"))
    model, tokenizer = load_model(device, args.cache)
    from transformers.modeling_flash_attention_utils import lazy_import_flash_attention

    (native, _, _, _, _), _ = lazy_import_flash_attention(FA3)
    report["status"] = "checking_attention"
    save()
    with torch.inference_mode():
        real, prompt, lengths = stock_q6(stock, prefix, model, tokenizer, args.cache, device)
        rng = torch.Generator(device=device).manual_seed(63)
        unequal_lengths = [1, 2, 5, 3]
        unequal_width = 511 + max(unequal_lengths)
        synthetic = []
        for heads in (15, 5, 5):
            t = torch.randn((4, unequal_width, heads, 64), generator=rng, device=device, dtype=torch.bfloat16)
            t[1:, :511] = t[:1, :511]
            synthetic.append(t)
        for name, qkv, p, lens, window in (("commonsense_qa_6", real, prompt, lengths, -1),
                                           ("unequal_window", synthetic, 511, unequal_lengths, 128)):
            try:
                if args.arm == "masked-fa4":
                    result = fa4_probe(arm, native, qkv, p, lens, window, device)
                else:
                    result = probe(native, extension, qkv, p, lens, window, device)
            except Exception as error:
                report.update(status="fixture_error", fixture=name, error=str(error))
                save()
                raise
            checks.append(dict(fixture=name, **result))
            save()
    if args.arm == "masked-fa4":
        failed = any(not item["bitwise_passed"] for item in checks)
        if args.core and all(item["isolation_passed"] for item in checks):
            from benchmark import EXAMPLES_PER_TASK, candidate_evaluation, correctness
            from masked_fa4 import warmed

            def candidate(audit=False):
                return candidate_evaluation(stock, prefix, model, tokenizer, device, None,
                                            audit=audit, prepare_kernel=arm.for_plan)

            def reference():
                return stock.evaluate_core(model, tokenizer, device, max_per_task=EXAMPLES_PER_TASK)

            report["status"] = "checking_core"
            save()
            with torch.inference_mode():
                audit = candidate(audit=True)
                used = sum(audit["counts"].get("kernel_" + kind, 0) for kind in ("one_token", "multi_token"))
                report["core"] = dict(audit=audit, comparison=correctness(reference(), audit["scores"], audit))
                failed |= used == 0 or not report["core"]["comparison"]["passed"]
                save()
                if used and report["core"]["comparison"]["slice_ok"]:
                    report["core"]["warm"] = {name: warmed(run, device, events=False) for name, run in
                                              (("stock_fa3", reference), ("masked_fa4", candidate))}
    else:
        failed = any(not item["matched_stock_schedule"] or not item["mutation_changed_own_answer"] or
                     item["prefix_qkv_bit_mismatches"] or
                     any(item[k]["mismatches"] for k in ("package", "tight", "wide", "changed_padding", "changed_sibling"))
                     for item in checks)
    report["status"] = "failed" if failed else "passed"
    save()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
