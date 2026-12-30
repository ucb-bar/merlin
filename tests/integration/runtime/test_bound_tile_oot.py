"""Execute an all-host choice for a bound tile through the regular OOT entry."""

import json
import os
from pathlib import Path
import shutil
import ctypes
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import SOURCE, reference_recipe
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_tile_signatures
from merlin.oot.repository.hooks import lower
from merlin.oot.repository.scaffold import create
from merlin.runtime.host_calls import compile_host_graph
from merlin.runtime.host_phase import HostProfile
from merlin.runtime.native import run_oot_session
from tests.tile_programs import source_program
from tests.unit.runtime.test_bound_tile_host import tile_inputs


@pytest.mark.parametrize(("target", "mapping", "engine", "portable_policy"), [
    ("gemmini", "matmul", "spike", False), ("gemmini", "matmul", "spike", True),
    ("mx_gemmini", "projection", "spike-mx", True),
    ("mx_gemmini", "matmul_fp4", "spike-mx", True),
    ("mx_gemmini", "matmul_fp6_lut", "spike-mx", True),
    ("atlas", "mxu0_matmul", None, True), ("atlas", "mxu1_matmul", None, True),
])
def test_bound_tile_host_phase_uses_the_placed_program(tmp_path, target, mapping, engine, portable_policy):
    if os.environ.get("MERLIN_RUNTIME_TEST_HOST") != "1":
        pytest.skip("set MERLIN_RUNTIME_TEST_HOST=1 when upstream MLIR, Spike and the RV64 toolchain are available")
    pytest.importorskip("m2m")
    torch = pytest.importorskip("torch")
    if target == "mx_gemmini" and not os.environ.get("MERLIN_EXT_MX_GEMMINI_SPIKE"):
        pytest.skip("set MERLIN_EXT_MX_GEMMINI_SPIKE to the directory of the MX-Gemmini libgemmini.so (examples/designs/mx_gemmini/.env.example)")
    from m2m.api import Argument
    from m2m.bundle import write_manifest, write_program

    spec = Path(__file__).resolve().parents[3] / "examples/designs" / target / "spec"
    design = load_design(spec)
    virtual = virtual_tile_signatures(design)[mapping]
    inputs = tile_inputs(virtual)
    result = evaluate_virtual_tile(design, mapping, *(value.tobytes() for value in inputs))
    def tensor(value):
        tensor = torch.from_numpy(value.view(np.int8))
        return tensor.view(torch.float8_e4m3fn) if virtual.element == "f8E4M3FN" else tensor

    expected = (torch.from_numpy(np.frombuffer(result, np.uint16).copy()).view(torch.bfloat16)
                if virtual.result == "bf16" else np.frombuffer(result, np.int32)).reshape(virtual.shapes[-1])
    bundle = tmp_path / "bundle"
    text = source_program(design, mapping)
    entry = write_program(bundle / "forward", mlir_text=text,
                          arguments=[Argument(i, f"input{i}", "input", None, tensor(value))
                                     for i, value in enumerate(inputs)], outputs=[expected])
    recipe = reference_recipe(design, mapping)
    recipe_path = bundle / "recipe.json"
    write_pretty_json(recipe_path, recipe)
    program = {"name": "forward", "dir": "forward", "census": {"integer_contractions": 0}, **entry}
    write_manifest(bundle, {"format": "as_authored", "workload": {"name": "bound_tile_host"},
                            "programs": [program],
                            "quantization": {"recipe": {"path": recipe_path.name, "schema": recipe["schema"],
                                                        "sha256": sha256_file(recipe_path)}}})
    oot = tmp_path / "oot"
    create(oot, target=design.name, flavor="xdsl", levels=None, design=spec, input="merlin.placed")
    if portable_policy:
        plan_path = oot / "global-opt/plan.json"
        plan = json.loads(plan_path.read_text())
        plan["placement"]["bound_tiles"] = "host"
        write_pretty_json(plan_path, plan)
    else:
        # The dialect can describe the tile even if its compiler does not admit a device route.
        manifest = oot / "merlin-oot.json"
        options = json.loads(manifest.read_text())
        options["tile_mappings"] = []
        options["accepts"].remove("dispatch_tile")
        write_pretty_json(manifest, options)
    out = tmp_path / "session"
    if engine is None:
        # Atlas's declaration has no runnable integrated host simulator. Use its
        # normal OOT prep and then the exact same upstream host compiler on x86.
        report = lower(oot, bundle, [design], out / "lowered", check_level="final")
        assert report["ok"]
        phase = out / "lowered/forward"
        assert json.loads((phase / "lowering.json").read_text())["check"]["final"]["cpu_golden_bit_exact"] == [True]
        assert json.loads((phase / "placement.json").read_text())["dispatches"] == 0
        compiler = shutil.which("cc")
        if compiler is None:
            pytest.skip("a native C compiler is required")
        triple = subprocess.check_output([compiler, "-dumpmachine"], text=True).strip()
        profile = HostProfile(target_triple=triple, object_flags=("-relocation-model=pic",))
        tools = SimpleNamespace(profile=profile, cc=compiler, cflags=(), child_env=lambda: None)
        module = ir.parse((phase / "interface.mlir").read_text())
        obj, _ = compile_host_graph(module, out, tools)
        library = out / "host.so"
        subprocess.run([compiler, "-shared", "-Wl,--no-undefined", obj, "-lm", "-o", library],
                       check=True, capture_output=True)
        host = ctypes.CDLL(str(library)).forward
        host.argtypes, host.restype = [ctypes.c_void_p] * 3, None
        observed = np.empty(virtual.shapes[-1], dtype=np.uint16)
        host(*(value.ctypes.data for value in inputs), observed.ctypes.data)
        assert observed.tobytes() == result
        return

    actual, = run_oot_session(oot, bundle, out, design=spec, engine=engine, timeout_s=60)
    assert actual.tobytes() == result
    receipt = json.loads((out / "session.json").read_text())
    assert receipt["engine_build"]["pinned"]
    assert receipt["phases"][0]["executor"] == "host"
    placed = json.loads((out / "lowered/forward/placement.json").read_text())
    assert placed["bound_tiles"][0]["placement"] == "host"
    assert placed["dispatches"] == 0
    compiled = json.loads((out / "phase-0/compile/compile.json").read_text())
    linked_input = compiled["placed_input"]
    assert linked_input["sha256"] == sha256_file(out / linked_input["source"])
    assert linked_input["native_input_sha256"] == sha256_file(out / "phase-0/source.mlir")
    assert SOURCE not in (out / "phase-0/source.mlir").read_text()
