import sys
from types import SimpleNamespace

from transformers.utils.generic import GeneralInterface

from gpt_lab.evaluate.core_shared_prefix import attention


def test_overlapping_scorers_preserve_other_registry_entries(monkeypatch):
    registry = GeneralInterface()
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry))
    first = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    second = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    with attention(first, None, None, None, 0):
        first_key = first.config._attn_implementation
        with attention(second, None, None, None, 0):
            second_key = second.config._attn_implementation
            assert registry[first_key] is not registry[second_key]
            monkeypatch.setitem(registry, "gpt_lab_other_test_backend", object())
        assert first_key in registry and second_key not in registry
    assert "gpt_lab_other_test_backend" in registry
    assert first_key not in registry
    assert first.config._attn_implementation == second.config._attn_implementation == "sdpa"
