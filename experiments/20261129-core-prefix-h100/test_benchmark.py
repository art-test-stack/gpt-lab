from copy import deepcopy

import pytest
import torch

from benchmark import BIT_CHECKS, attention_differences, correctness, fixtures_passed
from gpt_lab.evaluate.core_shared_prefix import layout


def test_correctness_ignores_runtimes_and_checks_slice_and_output_bits():
    stock = {"core/core": 0.25, "core/accuracy": 0.5, "core/max_per_task": 16, "core/step_time_ms": 100,
             "all_core_results": {str(i): {"num_examples": 16, "accuracy": 0.5, "centered_result": 0.25,
                                           "random_baseline": 33.3, "elapsed_time": 1.0} for i in range(22)}}
    candidate = deepcopy(stock)
    candidate["core/step_time_ms"] = 87
    candidate["all_core_results"]["0"]["elapsed_time"] = 3.2
    audit = {"counts": dict.fromkeys(BIT_CHECKS, 0) | {"examples_checked": 352}, "stock_repeat_changes": []}
    assert correctness(stock, candidate, audit)["passed"]
    for key in BIT_CHECKS:
        audit["counts"][key] = 1
        assert not correctness(stock, candidate, audit)["passed"]
        audit["counts"][key] = 0
    candidate["all_core_results"]["0"]["accuracy"] = 0.25
    assert not correctness(stock, candidate, audit)["passed"]
    candidate["all_core_results"]["0"]["accuracy"] = 0.5
    candidate["all_core_results"]["0"]["num_examples"] = 15
    assert not correctness(stock, candidate, audit)["slice_ok"]


@pytest.mark.parametrize(("logical_position", "expected_prefix", "expected_branch"), [(1, 1, 0), (3, 0, 1)])
def test_one_bit_in_second_stock_row_fails_preflight(logical_position, expected_prefix, expected_branch):
    plan = layout(([[10, 11, 12], [10, 11, 13, 14]], [2, 2], [3, 4]))
    packed = torch.arange(20, dtype=torch.float32).reshape(5, 2, 2)
    stock = torch.zeros((2, 2, 4, 2))
    stock[0, :, :3] = packed[:3].transpose(0, 1)
    stock[1] = packed[[0, 1, 3, 4]].transpose(0, 1)

    zero_bits = dict.fromkeys(BIT_CHECKS, 0)

    def fixture_report():
        attention = attention_differences(stock, packed, plan)
        row = attention | zero_bits | {"prefix_qkv_mismatches": 0, "padding_mutation_mismatches": 0}
        return {"6": {"fallback": None, "stock_repeat": zero_bits, "widths": {"5": row, "1024": row}}}

    assert fixtures_passed(fixture_report())
    stock.view(torch.int32)[1, 1, logical_position, 0] ^= 1
    fixtures = fixture_report()
    assert not fixtures_passed(fixtures)
    row = fixtures["6"]["widths"]["5"]
    assert row["valid_attention_mismatches"] == 1
    assert row["prefix_attention_mismatches"] == expected_prefix
    assert row["branch_attention_mismatches"] == expected_branch
    assert row["first_attention_bit_difference"]["stock_row"] == 1
    assert row["first_attention_bit_difference"]["logical_position"] == logical_position
