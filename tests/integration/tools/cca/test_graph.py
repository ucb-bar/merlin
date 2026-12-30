"""Exercise the retained placed MLP and ResNet mixed compilations."""

import os
from pathlib import Path

import pytest

from merlin.tools.cca.graph import graph_coverage


@pytest.mark.parametrize(
    "case,source,build,expected",
    [
        (
            "tinyllama-block-provenance",
            "decoder_layer0_mlp.mlir",
            "commands/decoder_layer0_mlp",
            {"matrix_schedule": 3},
        ),
        ("resnet-visible", "source.mlir", "checked", {"direct_contract": 53, "matrix_schedule": 1}),
    ],
)
def test_checked_scope(case, source, build, expected, tmp_path):
    if not (root := os.getenv("MERLIN_CCA_GRAPH_ROOT")):
        pytest.skip("set MERLIN_CCA_GRAPH_ROOT to a directory with the placed MLIR and compile output of tinyllama-block-provenance and resnet-visible")
    directory = Path(root) / case
    lexical = graph_coverage(directory / source)
    assert lexical["coverage"] == {"placed_only": sum(expected.values())}
    facts = os.getenv("MERLIN_GEMMINI_FACTS")
    result = graph_coverage(directory / source, directory / build, design="gemmini", facts=facts, probe_steps=1024)
    assert lexical["graph"]["sha256"] == result["graph"]["sha256"]
    if case.startswith("tinyllama"):
        (shared,) = result["connections"]["shared_inputs"]
        assert shared["value"] == 13 and shared["intervening_host_steps"] == [2]
    else:
        direct = [row["evidence"] for row in result["calls"] if row["coverage"] == "direct_contract"]
        assert sum("pointwise_dense_view" in e for e in direct) == 33
        assert direct[0]["workload"]["tensors"][0]["shape"] == [1, 224, 224, 3]
        if facts:
            for row in direct:
                probe = row["probe"]
                assert probe["status"]["steps"] == 1024 and probe["unknown_operands"] == 0
                assert sum(probe["commands"].values()) == probe["status"]["commands"] > 0
    assert result["coverage"] == expected
    assert len(result["uncovered_symbols"]) == expected.get("direct_contract", 0)
    assert result["executed_calls"] is None
    assert all("live_steps_inclusive" in v for v in result["graph"]["values"])
    changed = tmp_path / "changed.mlir"
    changed.write_bytes((directory / source).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="placed MLIR"):
        graph_coverage(changed, directory / build)
