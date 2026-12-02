"""Compile a checked resident Atlas virtual program without DRAM fallback."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

SELECTED_RTL = "0079c0541111197741a231c002e3843fa6f545b2"
VMEM_BYTES = 1048576
IMEM_BYTES = 65536


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def compile_resident_virtual(
    *,
    workload: str,
    virtual_ir: Path | None,
    source_receipt: Path | None,
    output: Path,
    compiler_bin: Path | None,
    compiler_source: Path | None,
    profile_kernel_cycles: bool = False,
) -> dict[str, object]:
    """Run the registered optimized pipeline; refuse any absent no-DRAM proof."""
    if output.exists():
        raise ValueError("output directory must be fresh")
    if virtual_ir is None:
        adapter = Path(__file__).resolve().parent
        source_cases = {
            "smolvla-gate32-k32": ("emit_gate_virtual.py", "gate32_full_k720", ("--k-panels", "1")),
            "smolvla-gate32-k720": ("emit_gate_virtual.py", "gate32_full_k720", ("--k-panels", "23")),
            "smolvla-gate-m50n64-k720": ("emit_gate_m64n64_virtual.py", "gate_full_m50n2048", ()),
            "smolvla-gate-m50n64-mixed-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                ("--mixed-units",),
            ),
            "smolvla-gate-m50n128-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                ("--n-tiles", "4"),
            ),
            "smolvla-gate-m50n128-mixed-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                ("--n-tiles", "4", "--mixed-units"),
            ),
            "smolvla-gate-m50n128-mixed-group2-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "2"),
            ),
            "smolvla-session-gate-m50n128-mixed-group2-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_session_n128",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "2"),
            ),
            "smolvla-chain-gate-m50n128-mixed-group2-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_quantized_chain_n128",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "2"),
            ),
            "smolvla-chain-gate-m50n128-mixed-group4-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_quantized_chain_n128",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "4"),
            ),
            "smolvla-chain-gate-m50n128-mixed-group2-resident-pack-cache-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_quantized_chain_n128",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "2", "--resident-pack-cache"),
            ),
            "smolvla-chain-gate-m50n128-mixed-group2-pack-lookahead-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_quantized_chain_n128",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "2", "--pack-lookahead"),
            ),
            "smolvla-chain-gate-m50n128-mxu0-group2-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_quantized_chain_n128",
                ("--n-tiles", "4", "--n-group-tiles", "2"),
            ),
            "smolvla-chain-gate-m50n128-mixed-group2-prepacked-weight-reuse-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_quantized_chain_n128",
                (
                    "--n-tiles",
                    "4",
                    "--mixed-units",
                    "--n-group-tiles",
                    "2",
                    "--prepacked-activation",
                    "--weight-reuse-across-m",
                ),
            ),
            "smolvla-gate-m50n128-mixed-group2-prepacked-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "2", "--prepacked-activation"),
            ),
            "smolvla-gate-m50n128-mixed-group2-weight-reuse-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "2", "--weight-reuse-across-m"),
            ),
            "smolvla-gate-m50n128-mixed-group2-weight-reuse-prepacked-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                (
                    "--n-tiles",
                    "4",
                    "--mixed-units",
                    "--n-group-tiles",
                    "2",
                    "--weight-reuse-across-m",
                    "--prepacked-activation",
                ),
            ),
            "smolvla-gate-m50n128-mixed-group1-weight-reuse-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                ("--n-tiles", "4", "--mixed-units", "--n-group-tiles", "1", "--weight-reuse-across-m"),
            ),
            "smolvla-gate-m50n128-group2-k720": (
                "emit_gate_m64n64_virtual.py",
                "gate_full_m50n2048",
                ("--n-tiles", "4", "--n-group-tiles", "2"),
            ),
        }
        for repeat in (1, 2, 4, 8, 16, 32, 64):
            source_cases[f"smolvla-chain-mxu0-repeat-r{repeat}-s2"] = (
                "emit_chain_mxu0_repeat_virtual.py",
                "gate_quantized_chain_n128",
                ("--repeats", str(repeat)),
            )
        if workload in {"smolvla-patch-conv-k768-tile", "smolvla-patch-conv-k768-raw-strip"}:
            emitter = (
                "emit_patch768_raw_strip_virtual.py"
                if workload == "smolvla-patch-conv-k768-raw-strip"
                else "emit_patch768_virtual.py"
            )
            fixture = adapter.parents[3] / "model2mlir" / "workloads" / "smolvla" / "fixtures" / "patch768_mxu0"
            fixture_npz = fixture / "panel.npz"
            emitter_args = []
        elif workload == "smolvla-q-rope-prefix32":
            emitter = "build_q_projection_rope_prefix32_virtual.py"
            fixture = adapter
            fixture_npz = fixture / "q_projection_prefix32_fixture.npz"
            emitter_args = []
        elif workload == "smolvla-q-rope-tail18":
            emitter = "build_q_projection_rope_tail18_virtual.py"
            fixture = adapter
            fixture_npz = fixture / "q_projection_tail18_fixture.npz"
            emitter_args = []
        elif workload == "smolvla-v-prefix32-xlu":
            emitter = "build_v_projection_prefix32_virtual.py"
            fixture = adapter
            fixture_npz = fixture / "v_projection_prefix32_fixture.npz"
            emitter_args = ["--transpose", "xlu"]
        elif workload == "smolvla-k-rope-prefix32":
            emitter = "build_k_projection_rope_prefix32_virtual.py"
            fixture = adapter
            fixture_npz = fixture / "k_projection_prefix32_fixture.npz"
            emitter_args = []
        elif workload == "smolvla-k-rope-prefix-next32":
            emitter = "build_k_projection_rope_prefix_next32_virtual.py"
            fixture = adapter
            fixture_npz = fixture / "k_projection_prefix_next32_fixture.npz"
            emitter_args = []
        else:
            case = source_cases.get(workload)
            if case is None:
                raise ValueError("no admitted source emitter for workload; supply --bringup-virtual-ir")
            emitter, fixture_name, emitter_args = case
            fixture = adapter / "fixtures" / fixture_name
            fixture_npz = fixture / "tile.npz"
        projection_fixture = workload in {
            "smolvla-q-rope-prefix32",
            "smolvla-q-rope-tail18",
            "smolvla-v-prefix32-xlu",
            "smolvla-k-rope-prefix32",
            "smolvla-k-rope-prefix-next32",
        }
        fixture_receipt = fixture / (
            "q_projection_prefix32_source_receipt.json"
            if workload == "smolvla-q-rope-prefix32"
            else "q_projection_tail18_source_receipt.json"
            if workload == "smolvla-q-rope-tail18"
            else "v_projection_prefix32_source_receipt.json"
            if workload == "smolvla-v-prefix32-xlu"
            else "k_projection_prefix32_source_receipt.json"
            if workload == "smolvla-k-rope-prefix32"
            else "k_projection_prefix_next32_source_receipt.json"
            if workload == "smolvla-k-rope-prefix-next32"
            else "receipt.json"
        )
        if not (adapter / emitter).is_file() or not fixture_npz.is_file() or not fixture_receipt.is_file():
            raise FileNotFoundError("admitted source emitter or pinned fixture is unavailable")
        if projection_fixture:
            if json.loads(fixture_receipt.read_text()).get("fixture_sha256") != _sha(fixture_npz.read_bytes()):
                raise ValueError("projection source fixture differs from its pinned capture receipt")
        output.mkdir(parents=True)
        source_dir = output / "source"
        if projection_fixture:
            source_dir.mkdir()
            virtual_ir = source_dir / "virtual.mlir"
            subprocess.run(
                [
                    sys.executable,
                    str(adapter / emitter),
                    "--fixture-receipt",
                    str(fixture_receipt),
                    "--out",
                    str(virtual_ir),
                    *emitter_args,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            source_receipt = source_dir / "receipt.json"
            source_receipt.write_text(
                json.dumps(
                    {
                        "schema": "merlin.atlas_projection_resident_source.v1",
                        "workload": workload,
                        "virtual_sha256": _sha(virtual_ir.read_bytes()),
                        "source_fixture_sha256": _sha(fixture_npz.read_bytes()),
                        "source_capture_receipt_sha256": _sha(fixture_receipt.read_bytes()),
                        "emitter_sha256": _sha((adapter / emitter).read_bytes()),
                    },
                    indent=2,
                )
                + "\n"
            )
        else:
            subprocess.run(
                [
                    sys.executable,
                    str(adapter / emitter),
                    "--fixture-npz",
                    str(fixture_npz),
                    "--fixture-receipt",
                    str(fixture_receipt),
                    *emitter_args,
                    "--out-dir",
                    str(source_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            virtual_ir = source_dir / "virtual.mlir"
            source_receipt = source_dir / "receipt.json"
    if compiler_bin is None:
        opt_path = shutil.which("atlas-opt")
        emit_path = shutil.which("atlas-emit")
        if not opt_path or not emit_path or Path(opt_path).resolve().parent != Path(emit_path).resolve().parent:
            raise FileNotFoundError("Atlas compiler tools must share a directory; pass --bringup-compiler-bin")
        compiler_bin = Path(opt_path).resolve().parent
    opt = compiler_bin / "atlas-opt"
    emit = compiler_bin / "atlas-emit"
    if not opt.is_file() or not emit.is_file():
        raise FileNotFoundError("--bringup-compiler-bin needs atlas-opt and atlas-emit")
    compiler_revision = None
    if compiler_source is not None:
        compiler_revision = subprocess.check_output(
            ["git", "-C", str(compiler_source), "rev-parse", "HEAD"], text=True
        ).strip()
        if subprocess.check_output(["git", "-C", str(compiler_source), "status", "--porcelain"], text=True).strip():
            raise ValueError("Atlas-MLIR source checkout has uncommitted changes")
    source = virtual_ir.read_text()
    if "atlas.resident_vmem" not in source or "atlas.virtual_start" not in source:
        raise ValueError("bringup input must be resident Atlas virtual IR")
    if any(name in source for name in ("atlas.virtual_dma", "atlas.virtual_input_", "atlas.virtual_output_")):
        raise ValueError("bringup input uses a DRAM boundary or virtual DMA")
    source_meta = None
    if source_receipt is not None:
        source_meta = json.loads(source_receipt.read_text())
        if source_meta.get("virtual_sha256") != _sha(source.encode()):
            raise ValueError("source receipt does not bind the supplied virtual IR")
    output.mkdir(parents=True, exist_ok=True)
    (output / "virtual.mlir").write_text(source)
    compiled = output / "compiled.mlir"
    # The single no-DRAM mode enables exact pinned-slot dependencies inside
    # Atlas's registered virtual schedule. The pass itself retains barriers
    # for every slot outside the verified full-resident input/output ABI.
    compiler_pass = (
        f"--atlas-compile=program-size-limit-bytes={IMEM_BYTES} "
        "precise-resident-slots=true prefetch-resident-weights=true"
    )
    if profile_kernel_cycles:
        compiler_pass += " profile-kernel-cycles=true"
    process = subprocess.run(
        [
            str(opt),
            compiler_pass,
            str(output / "virtual.mlir"),
            "-o",
            str(compiled),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    (output / "atlas-opt.stdout.txt").write_text(process.stdout)
    (output / "atlas-opt.stderr.txt").write_text(process.stderr)
    if process.returncode:
        return {
            "tool": "merlin-compile",
            "target": "atlas",
            "workload": workload,
            "status": "compile_error",
            "reason": f"registered --atlas-compile failed (exit {process.returncode}); see atlas-opt.stderr.txt",
            "output": str(output),
        }
    words = subprocess.check_output([str(emit), str(compiled)], text=True).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
    metadata = json.loads(subprocess.check_output([str(emit), "--program-json", str(compiled)], text=True))
    operations = {row["operation"] for row in metadata["instructions"]}
    profile_ops = [
        row for row in metadata["instructions"] if row.get("fields", {}).get("atlas.kernel_cycle_profile") is True
    ]
    profile_names = [row["operation"] for row in profile_ops]
    profile_exits = sum(row["operation"] == "atlas.trap" for row in metadata["instructions"])
    expected_profile_names = ["atlas.csr", "atlas.csr"] + [
        op for _ in range(profile_exits) for op in ("atlas.csr", "atlas.csr", "atlas.alu_reg", "atlas.csr")
    ]
    machine_text = compiled.read_text()
    if (
        len(image) > IMEM_BYTES
        or any(operation.startswith("atlas.dma") for operation in operations)
        or metadata.get("selected_rtl_revision") != SELECTED_RTL
        or "atlas.generated_from_virtual" not in machine_text
        or "atlas.resident_vmem" not in machine_text
        or (
            profile_kernel_cycles
            and (
                'atlas.kernel_cycle_profile = "dbg1-c00-delta32-v1"' not in machine_text
                or profile_exits < 1
                or profile_names != expected_profile_names
            )
        )
        or (not profile_kernel_cycles and (profile_ops or "atlas.kernel_cycle_profile" in machine_text))
    ):
        raise ValueError("compiled image violates IMEM, no-DMA, pinned RTL, or virtual provenance")
    (output / "program.bin").write_bytes(image)
    receipt = {
        "schema": "merlin.atlas_resident_virtual_compile.v1",
        "mode_flag": "--atlas-bringup-no-dram",
        "workload": workload,
        "selected_target": "Sophia Lake Atlas",
        "selected_rtl_revision": SELECTED_RTL,
        "vmem_bytes": VMEM_BYTES,
        "imem_bytes": IMEM_BYTES,
        "compiler_pass": compiler_pass,
        "compiler_source_revision": compiler_revision,
        "compiler_tool_sha256": _sha(opt.read_bytes()),
        "virtual_sha256": _sha(source.encode()),
        "source_receipt_sha256": _sha(source_receipt.read_bytes()) if source_receipt is not None else None,
        "source_receipt": source_meta,
        "compiled_ir_sha256": _sha(compiled.read_bytes()),
        "program_sha256": _sha(image),
        "program_bytes": len(image),
        "requires_dram": False,
        "dma_instruction_count": 0,
        "model_verified": False,
        "board_runs": 0,
    }
    if profile_kernel_cycles:
        receipt["kernel_cycle_profile"] = {
            "schema": "atlas.dbg1_c00_delta32.v1",
            "cycle_read_after": "ECALL status 5",
            "cycle_register": "DBG1/C11",
            "instret_register": "MMIO C01, clear before launch",
            "cycle_width_bits": 32,
            "model_verified": False,
        }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return {
        "tool": "merlin-compile",
        "target": "atlas",
        "workload": workload,
        "status": "compiled",
        "output": str(output),
        "binary": str(output / "program.bin"),
        "program_sha256": receipt["program_sha256"],
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("expected one JSON compile request")
    request = json.loads(sys.argv[1])
    expected = {
        "workload",
        "virtual_ir",
        "source_receipt",
        "output",
        "compiler_bin",
        "compiler_source",
        "profile_kernel_cycles",
    }
    if set(request) != expected:
        raise ValueError("unexpected bringup adapter request fields")
    if type(request["profile_kernel_cycles"]) is not bool:
        raise ValueError("profile_kernel_cycles must be a Boolean")
    result = compile_resident_virtual(
        workload=request["workload"],
        virtual_ir=Path(request["virtual_ir"]) if request["virtual_ir"] is not None else None,
        source_receipt=Path(request["source_receipt"]) if request["source_receipt"] is not None else None,
        output=Path(request["output"]),
        compiler_bin=Path(request["compiler_bin"]) if request["compiler_bin"] is not None else None,
        compiler_source=Path(request["compiler_source"]) if request["compiler_source"] is not None else None,
        profile_kernel_cycles=request["profile_kernel_cycles"],
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
