"""The adapter binds the multi-output bare-pointer interface of the archived kernel objects."""

import pytest

from tests.integration.designs.gemmini.replay.historical.timing_reference import adapter_source

CASE = {"kind": "matmul", "products": [
    {"lhs": "X", "rhs": "W", "output": "A"},
    {"lhs": "Y", "rhs": "W", "output": "B"},
]}
SLOT = {"caller_intermediates": [], "abi": ["W", "X", "A", "Y", "B"], "outputs": ["A", "B"]}


def test_shared_input_is_bound_once_and_both_outputs_complete():
    source = adapter_source(CASE, SLOT)
    assert "kernel_entry((void *)arg1, (void *)arg0, (void *)arg3, (void *)arg2, (void *)arg4);" in source
    assert source.endswith("kernel_complete(); }\n")


@pytest.mark.parametrize("change", [
    {"outputs": ["B", "A"]},
    {"caller_intermediates": ["workspace"]},
    {"abi": ["W", "X", "A", "X", "B"]},
])
def test_unmatched_historical_abi_is_refused(change):
    with pytest.raises(ValueError, match="unsupported archive ABI"):
        adapter_source(CASE, SLOT | change)
