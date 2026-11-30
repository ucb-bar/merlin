"""Compile a host-placed phase for the RV64 core that controls the accelerator."""

import json

from merlin.compiler.discovery import discover
from merlin.infra.mlir import tensor_to_llvm
from merlin.infra.processes import run

from .artifact import _llvm_tool, link_input


def phase_placement(program, contract, forms):
    """Use selected interface dispatches when available; prepared compilers may perform further rewrites."""
    if forms is not None:
        return {"executor": "oot" if forms else "host", "dispatch_forms": forms}
    if contract is None:
        return {"executor": "oot", "reason": "placement delegated to prepared-input compiler"}
    report = discover(contract, program.module, limit=1, regions_only=True)
    counts = {kind: len(report.get(kind, ())) for kind in ("regions", "rewrite_candidates", "conditional_candidates")}
    return {"executor": "oot" if any(counts.values()) else "host", "design_sha256": contract.sha256,
            "dispatch_candidates": counts}


def compile_host(source, directory, count, timeout):
    """Compile the prepared host computation, preserving the same bare-pointer ABI as OOT regions."""
    llvm = directory / "host.llvm.mlir"
    pipeline = tensor_to_llvm(bare_pointers=True)
    run([_llvm_tool("mlir-opt"), source, f"--pass-pipeline={pipeline}", "-o", llvm], timeout=timeout,
        log=directory / "mlir-opt.log")
    record = {"schema": "merlin.runtime.host-phase.v1", "abi": "merlin.c",
              "pipeline": pipeline, "stages": [{"level": "llvm", "ir": llvm.name}]}
    (directory / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    return link_input(directory, record, parameter_count=count)
