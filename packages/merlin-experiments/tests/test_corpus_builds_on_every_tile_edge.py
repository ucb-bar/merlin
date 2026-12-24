"""Every synthesized corpus entry builds, whatever the tile edge and whichever retained target asks."""

from __future__ import annotations

import copy

import pytest
import yaml
from merlin_experiments.phase0.sweeps import _resolve_flat_extents

from merlin.common.paths import repo_root
from merlin.targetgen import corpus_spec
from merlin.targetgen.corpus_form_table import declared_forms
from merlin.targetgen.corpus_synth import synthesize
from merlin.targetgen.software_spec import load_software_spec

_REQUIREMENTS = repo_root() / "experiments/reference-data/phase0/conformance"
_GEMMINI = repo_root() / "examples/gemmini/target"

#: The default datapath of each retained target: operand and accumulator dtype.
_DATAPATHS = {
    "atlas": ("fp8_e4m3", "bf16"),
    "gemmini": ("int8", "i32"),
    "mx_gemmini": ("mxfp8", "bf16"),
    "radiance": ("f32", "f32"),
    "saturn_opu": ("int8", "i32"),
    "saturn_opu_rvv": ("int8", "i32"),
}
_EDGES = (4, 8, 16, 32, 64)


@pytest.fixture(scope="module")
def software_spec():
    return load_software_spec(_GEMMINI / "software-spec.yaml")


@pytest.fixture(scope="module")
def forms(software_spec):
    contract = yaml.safe_load((_GEMMINI / "contracts/target_contract.yaml").read_text())
    return declared_forms(software_spec, contract)[0]


def _requirement(target, edge=None, forms=None):
    doc = yaml.safe_load((_REQUIREMENTS / f"{target}.yaml").read_text())
    if edge is not None:
        doc["boundaries"]["tile_edge"] = edge
        for probe in doc["boundaries"]["extent_probes"]:
            if probe["boundary"] == "tile_edge":
                probe["edge"] = edge
    if forms is not None:
        doc["declared_forms"] = forms
    return doc


def _synthesize(doc, **inputs):
    # An empty contract keeps the ambient registry out: only the requirement and the spec speak.
    return synthesize(doc, budget=2000, capability_contract=inputs.pop("contract", {}), **inputs)


def _build_all(target, doc, plan):
    """``{entry name: capsule}`` for every entry with a direct builder; none may fail."""
    operand, accumulator = _DATAPATHS[target]
    integer = corpus_spec.dtype_info(accumulator)[3]
    binding = corpus_spec.CorpusBinding(
        target=doc["target"],
        tile_dim=doc["boundaries"]["tile_edge"],
        operand_dtype=operand,
        accum_dtype=accumulator,
        integer=integer,
        tiers=["L0"],
        compare="exact_int" if integer else "tolerance_float",
        atol=None if integer else 0.1,
        rtol=None if integer else 0.1,
        requant_output_dtype="i8" if integer else None,
        requant_shift=3,
        scale_block=32,
        readout_inputs={},
    )
    built, failed = {}, {}
    for entry in plan["capsules"]:
        if entry.get("source") == "pytorch" or entry.get("op") not in corpus_spec.BUILDERS:
            continue
        _, bound = corpus_spec.entry_binding(entry, binding)
        try:
            built[entry["name"]] = corpus_spec.build(_resolve_flat_extents(copy.deepcopy(entry), bound), bound)[0]
        except ValueError as error:
            failed[entry["name"]] = str(error)
    assert not failed
    assert built
    return built


@pytest.mark.parametrize("edge", _EDGES)
@pytest.mark.parametrize("target", sorted(_DATAPATHS))
def test_every_entry_builds(target, edge, forms, software_spec):
    doc = _requirement(target, edge, forms)
    _build_all(target, doc, _synthesize(doc, software_spec=software_spec))


@pytest.mark.parametrize("edge", _EDGES)
def test_a_pool_reads_every_row_it_is_given(edge, software_spec):
    doc = _requirement("gemmini", edge)
    pool = _build_all("gemmini", doc, _synthesize(doc, software_spec=software_spec))["SY_epilogue_maxpool"]
    attrs = pool["operation"]["attributes"]
    rows = next(row["shape"][0] for row in pool["inputs"] if row["role"] == "input")
    height, width = attrs["pool_in_dims"]
    assert height * width == rows
    assert attrs["pool_size"] == attrs["pool_stride"] == [2, 2]


def _with_pool_range(spec, *, size, stride):
    spec = copy.deepcopy(spec)
    for row in spec["operations"]:
        program = (row.get("emission_obligations") or {}).get("execution_program") or {}
        for clause in (program.get("condition") or {}).get("all") or ():
            for key, (low, high) in {"size": size, "stride": stride}.items():
                if clause.get("path") == f"execution.pool_{key}":
                    clause.update(min=low, max=high)
    return spec


@pytest.mark.parametrize(
    ("size", "stride", "expected"), [((1, 3), (1, 3), (2, 2)), ((3, 4), (1, 4), (3, 3)), ((2, 2), (1, 1), (2, 1))]
)
@pytest.mark.parametrize("edge", _EDGES)
def test_the_pool_window_stays_in_the_declared_range(edge, size, stride, expected, software_spec):
    doc = _requirement("gemmini", edge)
    plan = _synthesize(doc, software_spec=_with_pool_range(software_spec, size=size, stride=stride))
    attrs = _build_all("gemmini", doc, plan)["SY_epilogue_maxpool"]["operation"]["attributes"]
    assert (attrs["pool_size"], attrs["pool_stride"]) == ([expected[0]] * 2, [expected[1]] * 2)
    assert "input_gaps" not in plan["provenance"]


def test_an_undeclared_pool_range_is_reported():
    assert "pool_window_range" in _synthesize(_requirement("gemmini"))["provenance"]["input_gaps"]


def test_a_float_target_drops_the_integer_forms_and_says_so(forms):
    plan = _synthesize(_requirement("atlas", forms=forms))
    dropped = plan["provenance"]["input_gaps"]["declared_forms_not_gradeable"]
    names = {entry["name"] for entry in plan["capsules"]}
    assert names == {entry["name"] for entry in _synthesize(_requirement("atlas"))["capsules"]}
    assert {row["form"] for row in dropped} >= set(forms["movement"])
    assert all(row["reason"] for row in dropped)
