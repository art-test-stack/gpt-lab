"""Configure the experiment's polar maps for per-head Muon Q/K matrices."""

import random
from functools import partial

import torch
import torch.distributed as dist

from gpt_lab.optim.kernels.muon import (
    _real_polar_express, muon_step_fused, paired_polar_express,
)
from gpt_lab.optim.strategies.muon import MuonStrategy


NORM_NAMES = (
    "weight_gradient_norm", "momentum_proposal_norm", "raw_polar_output_norm",
    "lr_scaled_update_norm", "decay_contribution_norm", "displacement_norm", "displacement_to_weight_norm",
)


def pairing_order(d_head, pairing):
    if d_head < 2 or d_head % 2:
        raise ValueError("Paired Muon needs an even head dimension")
    if pairing == "rope":
        return tuple(range(d_head))
    if pairing != "shuffled" or d_head < 4:
        raise ValueError("Shuffled Muon needs at least two genuine RoPE pairs")

    rng = random.Random(20261118)
    rows = list(range(d_head))
    while True:
        rng.shuffle(rows)
        # Both coordinates of a genuine pair have the same integer quotient.
        if all(a // 2 != b // 2 for a, b in zip(rows[::2], rows[1::2], strict=True)):
            return tuple(rows)


def pairing_indices(rows, device):
    inverse = sorted(range(len(rows)), key=rows.__getitem__)
    return torch.tensor(rows, device=device), torch.tensor(inverse, device=device)


def _control_polar(qk, ns_steps, dtype, *, arm, indices):
    joint = arm.startswith("joint-")
    if joint:
        qk = torch.cat(qk.chunk(2, dim=-3), dim=-1)
    if indices is not None:
        qk = qk.index_select(-2, indices[0])
    polar = _real_polar_express if arm == "joint-real" else paired_polar_express
    qk = polar(qk, ns_steps, dtype)
    if indices is not None:
        qk = qk.index_select(-2, indices[1])
    return torch.cat(qk.chunk(2, dim=-1), dim=-3) if joint else qk


# Compile the package update and sampled reductions together.
_muon_step = muon_step_fused.__wrapped__


@torch.compile(dynamic=False, fullgraph=True)
def _study_step(grads, weights, *args, sample=None, **kwargs):
    if sample is None:
        return _muon_step(grads, weights, *args, **kwargs)

    def norm(tensor):
        return torch.linalg.vector_norm(tensor.float(), dim=(-2, -1))

    gradient_norm = norm(grads[sample])
    before = weights[sample].float()
    raw, update, decay = _muon_step(grads, weights, *args, return_directions=True, **kwargs)
    # Muon writes the Nesterov proposal into its stacked gradient buffer.
    displacement = norm(weights[sample].float() - before)
    weight_norm = norm(before)
    ratio = torch.where(weight_norm > 0, displacement / weight_norm, float("nan"))
    return torch.stack((gradient_norm, norm(grads[sample]), norm(raw[sample]),
                        norm(update[sample]), norm(decay[sample]), displacement, ratio), dim=-1)


class ExperimentMuonStrategy(MuonStrategy):
    step_kernel = staticmethod(_study_step)

    def __init__(self, optimizer):
        super().__init__(optimizer)
        self.indices = {}
        self.samples = {}
        self.sample_names = []
        self.recorded = []
        self.monitor = False

    def _kernel_kwargs(self, group):
        kwargs = super()._kernel_kwargs(group)
        pairing = group.get("qkv_pairing")
        if pairing and pairing[0] not in ("real", "rope"):
            arm, qk_heads, rows = pairing
            kwargs["paired_heads"] = qk_heads
            kwargs["qk_polar"] = partial(_control_polar, arm=arm, indices=self.indices.get(rows))
        if self.monitor and (sample := self.samples.get(group["params"][0])) is not None:
            kwargs["sample"] = sample[:2]
        return kwargs

    def _update_matrices(self, group, *args):
        values = super()._update_matrices(group, *args)
        if values is not None:
            self.recorded.append((self.samples[group["params"][0]][2], values))

    def collect_norms(self):
        context = self.opt.comp_info
        norms = torch.zeros(len(self.sample_names), len(NORM_NAMES), device=context.device, dtype=torch.float32)
        for slots, values in self.recorded:
            norms.index_copy_(0, slots, values)
        self.recorded.clear()
        if context.is_distributed:
            dist.reduce(norms, dst=0, op=dist.ReduceOp.SUM)
        if context.rank != 0:
            return None
        return {
            f"{sample}/{name}": value
            for sample, row in zip(self.sample_names, norms.tolist(), strict=True)
            for name, value in zip(NORM_NAMES, row, strict=True)
        }


def sampled_indices(count):
    return sorted({0, (count - 1) // 2, count - 1})


def configure_experiment_muon(model, optimizer, *, pairing, monitor_qk_norms=False, resume=False):
    if model.config.positional_encoding != "rope":
        raise ValueError("The paired Muon experiment requires rotary positional encoding")

    strategy = ExperimentMuonStrategy(optimizer)
    attentions = [block.attention for block in model.blocks]
    if pairing.startswith("joint-") and any(
        attention.n_heads != attention.n_kv_heads for attention in attentions
    ):
        raise ValueError(f"{pairing} requires equal query and key head counts")
    attention_by_weight = {attention.qkv_proj.weight: attention for attention in attentions}
    samples_by_weight = {}
    if monitor_qk_norms:
        for layer in sampled_indices(len(attentions)):
            attention = attentions[layer]
            samples = []
            for projection, count, offset in (("q", attention.n_heads, 0),
                                               ("k", attention.n_kv_heads, attention.n_heads)):
                for head in sampled_indices(count):
                    samples.append((offset + head, len(strategy.sample_names)))
                    strategy.sample_names.append(f"qk/{projection}/layer_{layer}/head_{head}")
            samples_by_weight[attention.qkv_proj.weight] = samples

    context = optimizer.comp_info
    configured = set()
    for group in optimizer.param_groups:
        weights = group["params"]
        if not weights:
            continue
        attention = attention_by_weight.get(weights[0])
        if attention is None:
            continue
        heads = attention.n_heads + 2 * attention.n_kv_heads
        d_head = attention.d_head
        if (
            group["opt"] != "muon" or group["ns_steps"] != 5
            or group.get("qkv_split_sizes") != (d_head,) * heads
        ):
            raise ValueError("The experiment requires per-head Muon with five Polar Express steps")
        configured.update(weights)
        existing = group.get("qkv_pairing")
        if existing and existing[0] != pairing:
            raise ValueError("Cannot resume with a different Muon Q/K pairing")
        if pairing == "rope" and existing is None and not resume:
            raise ValueError("The genuine arm requires the rope optimizer profile")
        # Older study runs saved a head profile and the arm in the optimizer checkpoint.
        if pairing != "rope" or existing is None:
            basis = pairing.removeprefix("joint-")
            rows = () if basis == "real" else pairing_order(d_head, basis)
            group["qkv_pairing"] = (pairing, attention.n_heads + attention.n_kv_heads, rows)
            if basis == "shuffled" and rows not in strategy.indices:
                strategy.indices[rows] = pairing_indices(rows, weights[0].device)

        if not monitor_qk_norms:
            continue
        # Match PR #50's whole-matrix owner slots, including the final partial chunk.
        chunk = (len(weights) + context.world_size - 1) // context.world_size
        start = context.rank * chunk
        owned = [
            (position, head, slot)
            for position, p in enumerate(weights[start:start + chunk])
            for head, slot in samples_by_weight.get(p, ())
        ]
        if owned:
            strategy.samples[weights[0]] = tuple(torch.tensor(axis, device=weights[0].device) for axis in zip(*owned))

    if configured != attention_by_weight.keys():
        raise ValueError("Every fused QKV weight must be in a per-head Muon group")
    if monitor_qk_norms or pairing not in ("real", "rope"):
        optimizer.backend.strategies["muon"] = strategy
    return {"pairing": pairing}
