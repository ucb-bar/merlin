"""A profile must describe the same machine in each authored view."""

from pathlib import Path

import pytest

from examples.designs.atlas.spec.config import AtlasConfig
from examples.designs.muon.spec.config import MuonConfig
from examples.designs.rvv.spec.config import RvvConfig
from examples.designs.vortex.spec.config import VortexConfig
from examples.designs.vta.spec.config import VtaConfig
from merlin.contracts import load_design
from merlin.contracts.structure import component_specs


@pytest.mark.parametrize(("make", "reason"), [
    (lambda: AtlasConfig(mreg_banks=64), "two registers"),
    (lambda: AtlasConfig(tile=16), "tile width"),
    (lambda: AtlasConfig(dma_outstanding=128), "source IDs"),
    (lambda: AtlasConfig(inner_product_cuts=(1, 1)), "pipeline cuts"),
    (lambda: AtlasConfig(inner_product_cuts=(4,)), "pipeline cuts"),
    (lambda: RvvConfig(vl=0), "vl"),
    (lambda: RvvConfig(sew=24), "active slice"),
    (lambda: MuonConfig(threads=True), "threads"),
    (lambda: MuonConfig(threads=14), "floating-point packets"),
    (lambda: MuonConfig(physical_registers=128, registers=64), "8-bit instruction"),
    (lambda: MuonConfig(register_banks_per_copy=3), "collector banks"),
    (lambda: VortexConfig(barrier_slots=0), "barrier_slots"),
    (lambda: VortexConfig(barrier_slots=3), "slot count"),
    (lambda: VortexConfig(lanes=8), "SIMD packets"),
    (lambda: VortexConfig(shared_bytes=16388), "bank rows"),
    (lambda: VtaConfig(batch=0), "batch"),
    (lambda: VtaConfig(weight_bytes=257), "power-of-two"),
    (lambda: VtaConfig(input_bytes=1 << 25), "micro-op width"),
    (lambda: VtaConfig(input_bytes=1 << 14), "weight index offset"),
    (lambda: VtaConfig(block=4), "bus beat"),
])
def test_invalid_dimensions_fail_before_encoding(make, reason):
    with pytest.raises(ValueError, match=reason):
        make()


@pytest.mark.parametrize("root", component_specs(Path("examples/designs")), ids=lambda p: p.parent.name)
def test_example_application_scope(root):
    application = load_design(root).application
    names = {row["id"] for row in application["workloads"]}
    assert {"resnet50", "tiny_llama", "smolvla"} <= names
    assert application["acceptance"]


def test_fresh_catalog_includes_cross_family_rules():
    from examples.designs.gemmini.spec.isa import GemminiISA

    fresh = GemminiISA()
    exported = load_design(Path("examples/designs/gemmini/spec")).isa
    assert fresh.build() == exported["instructions"]
    assert fresh.controllers == exported["controllers"]
    assert any(form.get("issue_effect") for entry in fresh.build() for form in entry["payloads"])


@pytest.mark.parametrize(("file", "before", "after", "reason"), [
    ("config", "frozen=True", "frozen=False", "frozen=True"),
    ("config", "CONFIG = RvvConfig()", "CONFIG = object()", "select CONFIG"),
    ("isa_encoding", "class RvvEncoding:", "class Other:", "RvvEncoding"),
    ("isa_encoding", "class RvvEncoding:", "class ExtraEncoding: pass\nclass RvvEncoding:", "RvvEncoding"),
    ("isa", "UNRESOLVED = (", "CATALOG.issue.reset()\nUNRESOLVED = (", "derives CATALOG"),
    ("isa", "VSUB_VV   =", "VADD_VV = vd.write(vs2 - vs1)\n        VSUB_VV   =", "duplicate equation for VADD_VV"),
    ("isa", "encoding=RvvEncoding", "encoding=object", "bind encoding"),
    ("isa", "UNRESOLVED = (", "local = RvvISA()\nCATALOG = local\nUNRESOLVED = (", "derives CATALOG"),
    ("nums", "def numerics()", "def numerics(width: int)", "callable numerics"),
    ("sw", "def lanes(", "async def helper(self) -> None: pass\n\n    def lanes(", "asynchronous"),
    ("sw", "port = DirectPort(", "port = object(", "expected port = DirectPort"),
    ("sw", "def lanes(", "def storage(", "supplies storage"),
    ("sw", "def lanes(", "def execution(", "supplies execution"),
    ("sw", "def lanes(", "def edges(", "expected def lanes"),
    ("sw", "def lanes(", "def helper(self) -> None: pass\n\n    def lanes(", "in order"),
    ("app", "def application()", "def application(*, extra: int)", "callable application"),
    ("sys", "def systems(", "def untyped(x): pass\n\ndef systems(", "untyped"),
    ("sys", "design: Design", "x: Design", "systems parameter"),
])
def test_view_drift_is_rejected_without_import(tmp_path, file, before, after, reason):
    from merlin.contracts.structure import check_structure

    for path in Path("examples/designs/rvv/spec").glob("*.py"):
        text = path.read_text()
        if path.stem == file:
            assert before in text
            text = text.replace(before, after, 1)
        (tmp_path / path.name).write_text('raise AssertionError("do not import")\n' + text)
    with pytest.raises(ValueError, match=reason):
        check_structure(tmp_path)


def test_composition_checks_use_the_same_rules(tmp_path):
    from merlin.contracts.structure import check_structure

    text = Path("examples/designs/saturn/spec/sys.py").read_text()
    source = tmp_path / "sys.py"
    source.write_text(text + "\ndef check(x): pass\n")
    with pytest.raises(ValueError, match="return of check"):
        check_structure(tmp_path)
    source.write_text(text + "\nfrom merlin.contracts.kernels import Kernel\nKernel()\n")
    with pytest.raises(ValueError, match="declare Kernel in sw.py"):
        check_structure(tmp_path)


def test_batch_lint_collects_all_failures(tmp_path):
    from argparse import Namespace

    from merlin.contracts.cli import _lint

    for name in ("one", "two"):
        (tmp_path / name / "spec").mkdir(parents=True)
    with pytest.raises(ValueError, match=r"(?s)one/spec/config.py.*two/spec/config.py"):
        _lint(Namespace(all=True, spec=tmp_path, python=False, effects=False))


def test_inventory_distinguishes_bindings_from_numerical_candidates():
    from merlin.testgen.qualification.inventory import inspect_package

    designs = Path("examples/designs")
    packet = inspect_package(designs / "vta/spec")["component"]
    assert packet["forms"]["LOAD"]["packet_route"]
    assert "numerical_candidates" not in packet["forms"]["LOAD"]["evidence"]
    for packet_name in ("GEMM", "ALU"):
        assert "numerical_candidates" in packet["forms"][packet_name]["evidence"]
    child = inspect_package(designs / "iris/spec")
    assert set(child["files"]) == {"sys.py"} and "component" not in child
    assert "saturn/rvv/isa.py" in child["inherited_files"]
    units = child["systems"]["iris"]["interfaces"]
    assert units["hart0/vector"]["implementation_sha256"]
    assert units["hart0/matrix"]["implementation_sha256"] is None


def test_review_inventory_profiles_execution_families_and_composition():
    from merlin.testgen.qualification.inventory import inspect_package

    roots = Path("examples/designs")
    v = inspect_package(roots / "rvv/spec", qualify=True)
    assert v["component"]["evidence_counts"]["vector_transfer"] == 24
    assert v["component"]["guards"]["witnesses_sha256"] is None
    instance = v["systems"]["rvv"]["qualification"]["components"]["vector/vector"]
    assert all(c["status"] == "blocked" for c in instance["register_chains"].values())

    r = inspect_package(roots / "radiance/spec", qualify=True)
    assert len(r["component_inputs"]) == 6 and "mx_gemmini/isa.py" in r["component_inputs"]
    assert len(r["inherited_files"]) == 7 and "muon/isa.py" in r["inherited_files"]
    qualification = r["systems"]["radiance"]["qualification"]
    assert qualification["mailbox"]["scope"] == "encoded_transport"
    assert qualification["components"]["core0/simt"]["register_chains"]
    assert not qualification["device_executed"]

    g = inspect_package(roots / "gemmini/spec", qualify=True)["component"]
    guards = g["guards"]
    assert guards["negative"] == 5 and guards["positive"] + guards["negative"] == guards["matched"]
    assert guards["witnesses_sha256"] and not guards["device_executed"]
