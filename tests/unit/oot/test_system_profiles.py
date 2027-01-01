"""Composition is distinct from successful lowering or linking."""

from dataclasses import replace
from pathlib import Path

import pytest
from oot_fixtures import make_base, make_extension

from merlin.contracts.authored import load_systems
from merlin.contracts.hardware.components import Component, Core, System
from merlin.contracts.hardware.systems import Backend, compiler_plan
from merlin.contracts.structure import check_structure
from merlin.oot.repository.systems import bind


def test_component_and_system_only_packages():
    root = Path("examples/designs")
    (rvv,), hashes = load_systems(root / "rvv/spec")
    (base, rtl), middle = load_systems(root / "saturn/spec")
    assert rtl.name == "saturn_ee290" and rtl.lineage == base.lineage
    (first,), left = load_systems(root / "kodiak/spec")
    (second,), right = load_systems(root / "iris/spec")
    assert len(hashes) == 7 and len(middle) == 8 and len(left) == len(right) == 9
    for name, digest in hashes.items():
        assert middle[f"rvv/{name}"] == left[f"saturn/rvv/{name}"] == right[f"saturn/rvv/{name}"] == digest
    assert not rvv.lineage and base.lineage == ("rvv",)
    assert first.lineage == second.lineage == ("rvv", "saturn")
    assert rtl.unresolved and not (rvv.unresolved or base.unresolved or first.unresolved or second.unresolved)
    assert rtl.compare(base)["work"][0]["sources"][0]["action"] == "review_contract"
    child = rtl.derive("worker", cores=rtl.cores, unresolved=("Check the return port.",))
    assert child.record()["unresolved"] == [*rtl.unresolved, "Check the return port."]
    with pytest.raises(ValueError, match="inherited system limitations"):
        replace(child, unresolved=()).check_parent(rtl)
    assert not rvv.component("vector").modes
    assert first.component("vector") == base.component("vector").vector_mode(
        "vector", register_bits=512, dlen=256, element_bits=8, active=8)
    assert first.compare(base)["work"][0]["sources"][0]["action"] == "retarget_geometry"
    assert first.component("matrix").commands != second.component("matrix").commands
    assert compiler_plan(base)["roots"] == {"rvv": ["rvv"]}
    assert compiler_plan(first)["roots"] == {"kodiak": ["kodiak", "rvv"]}
    assert compiler_plan(second)["locations"] == {"hart0": ["iris"], "hart1": ["iris"], "hart2": ["rvv"]}
    (solo,), source = load_systems(root / "muon/spec")
    (combined,), hashes = load_systems(root / "radiance/spec")
    assert len(source) == 7
    files = {f"mx_gemmini/{p.name}" for p in (root / "mx_gemmini/spec").glob("*.py")}
    assert len(files) == 6
    assert set(hashes) == {"sys.py", *(f"muon/{key}" for key in source), *files}
    assert all(hashes[f"muon/{key}"] == digest for key, digest in source.items())
    assert solo.component("simt").record()["implementation_sha256"] is not None
    assert combined.lineage == ("muon",)
    assert len(solo.cores) == 1 and len(combined.cores) == 2
    assert solo.cores[0].components == combined.cores[1].components
    assert compiler_plan(combined)["roots"] == {"muon": ["muon"], "mx_gemmini": ["mx_gemmini"]}
    assert compiler_plan(combined)["coordinator"] == "radiance"
    assert combined.fabric.pointer_bits == 32
    assert combined.shared[0].role == "matrix"
    assert bind(combined, {})["status"] == "planned"
    for handoff in combined.fabric.handoffs:
        handoff.check(handoff.events)
        for i in range(len(handoff.events)):
            with pytest.raises(ValueError, match="order"):
                handoff.check(handoff.events[:i] + handoff.events[i+1:])


def test_external_file_never_runs(tmp_path):
    spec = tmp_path / "demo/spec"
    spec.mkdir(parents=True)
    script = spec / "sys.py"
    script.write_text('raise RuntimeError()\ndef systems() -> tuple[System, ...]: ...')
    assert check_structure(spec) == "demo"
    with pytest.raises(ValueError, match="trusted"):
        load_systems(spec)
    script.write_text("def systems(): ...")
    with pytest.raises(ValueError, match="expected def"):
        check_structure(spec)


def test_compiler_ownership_and_local_inheritance():
    a = Component("a", ("read",), (), unresolved=("test",))
    b = replace(a, role="b")
    peer = System("test", (Core("left", (a,)), Core("right", (b,))),
                  backends=(Backend("first", "a"), Backend("second", "b")))
    assert len(compiler_plan(peer)["roots"]) == 2
    with pytest.raises(ValueError, match="same location"):
        replace(peer, backends=(peer.backends[0], Backend("second", "b", extends="first")))
    with pytest.raises(ValueError, match="cyclic"):
        replace(peer, backends=(Backend("first", "a", "second"), Backend("second", "b", "first")))
    with pytest.raises(ValueError, match="exactly one"):
        replace(peer, backends=(peer.backends[0], peer.backends[0]))
    with pytest.raises(ValueError, match="exactly the compiler roots"):
        bind(peer, {"first": Path(".")})


def test_static_binding_uses_the_pinned_base_and_actual_ownership(tmp_path):
    base = make_base(tmp_path / "base")
    extension = make_extension(tmp_path / "extension", base)
    unit = Component("core", ("add",), (), unresolved=("test",))
    matrix = replace(unit, role="array")
    system = System("test", (Core("wide", (unit, matrix)), Core("small", (unit,))),
                    backends=(Backend("gemmini", "core"), Backend("saturn_gemmini", "array", "gemmini")))
    roots = {"gemmini": base, "saturn_gemmini": extension}
    checked = bind(system, roots)
    assert checked["status"] == "manifests_checked"
    assert checked["roots"]["saturn_gemmini"]["owners"]["base.elementwise"] == ["gemmini"]
    assert "linking" in checked["unverified"]
    with pytest.raises(ValueError, match="extension chain"):
        bind(system, {**roots, "saturn_gemmini": base})
    (base / "changed.txt").write_text("drift")
    with pytest.raises(ValueError, match="inconsistent compiler"):
        bind(system, roots)


def test_peer_repositories_have_independent_compiler_roots(tmp_path, monkeypatch):
    from merlin.oot.repository import scaffold

    units = tuple(Component(role, ("issue",), (), unresolved=("probe",)) for role in ("a", "b"))
    system = System("test", (Core("cpu", units[:1]),), shared=units[1:],
                    backends=(Backend("north", "a"), Backend("south", "b")))
    repos = {target: tmp_path / target for target in ("north", "south")}
    for target, path in repos.items():
        scaffold.create(path, target=target, flavor="xdsl", levels=["tile", "isa"])
    checked = bind(system, repos)
    assert checked["tree_sha256"].keys() == repos.keys()
    assert checked["roots"]["north"]["chain"] == ["north"]
    assert checked["roots"]["south"]["chain"] == ["south"]
    with pytest.raises(ValueError, match="extension chain"):
        bind(system, dict(repos, south=repos["north"]))
    monkeypatch.setenv("MERLIN_COMPILER_PROFILE", "native")
    with pytest.raises(ValueError, match="explicit OOT"):
        bind(system, repos)


def test_shared_placement_and_protocol_changes_invalidate_reuse():
    (solo,), _ = load_systems(Path("examples/designs/muon/spec"))
    (system,), _ = load_systems(Path("examples/designs/radiance/spec"))
    comparison = system.compare(solo)
    assert comparison["system_changes"] == ["compilers", "fabric", "shared"]
    assert comparison["work"][-1] == {"core": "shared", "role": "matrix", "sources": []}
    with pytest.raises(ValueError, match="bank counts"):
        replace(system, fabric=replace(system.fabric, banks=2))
    changed = replace(system, fabric=replace(system.fabric, size_bytes=64 * 1024))
    comparison = changed.compare(system)
    assert comparison["system_changes"] == ["fabric"]
    assert comparison["work"][-1]["sources"][0]["core"] == "shared"
    assert all(src["action"] == "review_contract" for row in comparison["work"] for src in row["sources"])
    local = Core("local", (*solo.cores[0].components, *system.shared))
    moved = replace(system, cores=(local,), shared=())
    assert moved.compare(system)["work"][-1]["sources"] == []
    assert system.compare(moved)["work"][-1]["sources"] == []
    with pytest.raises(ValueError, match="core names"):
        replace(system, cores=(replace(local, name="shared"),), shared=())


def test_parent_must_be_trusted_and_acyclic(tmp_path, monkeypatch):
    from merlin.contracts import authored

    monkeypatch.setattr(authored, "_DESIGNS", tmp_path)

    def package(name, parent):
        root = tmp_path / name / "spec"
        root.mkdir(parents=True, exist_ok=True)
        (root / "sys.py").write_text(
            f'PARENT = "{parent}"\nraise AssertionError("must not execute")\n'
            'def systems(parent: System) -> tuple[System, ...]: ...\n'
        )
        return root

    child = package("child", "base")
    with pytest.raises(ValueError, match="missing trusted parent"):
        load_systems(child)
    package("base", "child")
    with pytest.raises(ValueError, match="cyclic system inheritance"):
        load_systems(child)
    package("base", "../external")
    with pytest.raises(ValueError, match="literal PARENT"):
        load_systems(child)


def test_derived_system_keeps_parent_instruction_semantics():
    (parent, _), _ = load_systems(Path("examples/designs/saturn/spec"))
    vector = parent.component("vector")
    with pytest.raises(ValueError, match="capacity"):
        vector.vector_mode("vector", register_bits=32, element_bits=8, active=8)
    for changed in (replace(vector, commands=("other",)), replace(vector, _mappings=())):
        with pytest.raises(ValueError, match="inherited component interface"):
            parent.derive("child", cores=(Core("core", (changed,)),))
    with pytest.raises(ValueError, match="derived from"):
        replace(parent, name="child").check_parent(parent)


def test_cli_keeps_system_identity_and_requires_all_roots(tmp_path):
    import json

    from merlin.contracts.cli import main

    out = tmp_path / "system.json"
    command = ["system", "examples/designs/iris/spec", "--out", str(out)]
    assert main(command + ["--profile", "other"]) == 2
    assert main(command + ["--oot", f"iris={tmp_path}"]) == 2
    assert not out.exists()
    assert main(command) == 0
    before = out.read_bytes()
    report = json.loads(before)
    assert report["systems"]["iris"]["inherits"] == ["rvv", "saturn"]
    assert report["systems"]["iris"]["bindings"] == {"status": "planned", "required": ["iris", "rvv"]}
    assert main(command) == 2
    assert out.read_bytes() == before


@pytest.mark.parametrize("arg", ["missing: Design", "missing: str", "missing: Design = None", "test: Design"])
def test_component_parameters_are_checked_before_execution(tmp_path, monkeypatch, arg):
    from merlin.contracts import authored

    monkeypatch.setattr(authored, "_DESIGNS", tmp_path)
    spec = tmp_path / "test/spec"
    spec.mkdir(parents=True)
    (spec / "sys.py").write_text(
        'raise AssertionError("must not execute")\n'
        f'def systems(*, {arg}) -> tuple[System, ...]: ...\n'
    )
    with pytest.raises(ValueError, match="missing trusted component|system inputs"):
        load_systems(spec)
