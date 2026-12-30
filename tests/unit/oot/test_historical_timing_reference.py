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


def test_refinement_binds_inventory_interface_and_image_to_the_same_object(tmp_path, monkeypatch):
    from merlin.common.digest import canonical_sha256, sha256_file
    from merlin.oot.grading.measurement import write
    from tests.integration.designs.gemmini.replay.historical import timing_reference as ref

    case = {"case_id": "projection", "interface_sha256": "a" * 64}
    directory = tmp_path / case["case_id"]
    directory.mkdir()
    obj = directory / "kernel.o"
    obj.write_bytes(b"original")
    slot = dict(system=ref.EXO, kernel_o_sha256=sha256_file(obj))
    receipt = directory / "result.json"
    write(receipt, dict(case, system=ref.EXO, kernel_sha256=sha256_file(obj)))
    monkeypatch.setattr(ref, "EXO_RESULTS", canonical_sha256({directory.name: sha256_file(receipt)}))
    files = ref.exo_inventory(tmp_path, {directory.name: slot})
    assert ref.checked_object(tmp_path, files, case, slot) == obj
    with pytest.raises(ValueError, match="interface"):
        ref.checked_object(tmp_path, files, dict(case, interface_sha256="b" * 64), slot)
    with pytest.raises(ValueError, match="changed expert"):
        ref.exo_inventory(tmp_path, {})
    obj.write_bytes(b"other")
    with pytest.raises(ValueError, match="input changed"):
        ref.checked_object(tmp_path, files, case, slot)
