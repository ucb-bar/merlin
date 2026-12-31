"""Compile and check interface variants on the same admitted capture."""

from pathlib import Path

from merlin.api import load_bundle
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.common.placed_ir import UNITS
from merlin.compiler.frontend import ir
from merlin.compiler.interface import verify as verify_interface
from merlin.compiler.placement.outlined import verify as verify_placed
from merlin.contracts import load_design
from merlin.contracts.dialects.tile_runner import run_program
from merlin.oot.grading import probe
from merlin.oot.repository import hooks
from merlin.oot.repository.manifest import load
from merlin.runtime.device_image import emit_image_call, image_adapter
from merlin.verification.numerical import load_program


def check_interfaces(repository, bundle, program, variants, out, *, mode, design=None,
                     engine=None, sims=None, exact_float=False, platform=None, timeout_s=300):
    """Use the generated tile interpreter, OOT image checker, or RV64 harness.

    The bundle is admitted before its byte buffers reach the verifier. Only the
    compile context goes to the compiler. Device-specific checkers are declared
    by their OOT's runtime profile.
    """
    if mode not in ("tile", "image", "rv64"):
        raise ValueError(f"unknown interface verification mode {mode!r}")
    repository, out = Path(repository).resolve(), Path(out)
    reserved = {"", ".", "..", "context.json", "verification.json", "virtual-trial.json"}
    if not variants or any(name in reserved or Path(name).name != name for name in variants):
        raise ValueError("interface variants need distinct local directory names")
    if out.exists():
        raise FileExistsError(f"interface verification requires fresh output: {out}")
    variants = {name: Path(interface).resolve(strict=True) for name, interface in variants.items()}
    capture = load_bundle(bundle)
    selected_program = capture.program(program)
    if mode == "rv64":
        from merlin.oot.grading.run import run_interfaces

        if not engine:
            raise ValueError("RV64 verification requires a simulator engine")
        if design is not None and load(repository).target != load_design(design).name:
            raise ValueError("OOT and selected design targets differ")
        choice, arms, count = run_interfaces(repository, capture, program, variants, out,
                                            engine=engine, design=design, sims=sims, exact_float=exact_float,
                                            timeout_s=timeout_s)
        counts = {"output_elements_checked": count}
        if selected_program.results and all(result.tensor.dtype == "bf16" for result in selected_program.results):
            counts["bf16_words_checked"] = count
        arms = {name: row | counts for name, row in arms.items()}
        write_pretty_json(out / "verification.json", {"engine": choice.engine.name, "build": choice.engine_build,
                                                      "arms": arms})
        return arms

    if design is None:
        raise ValueError(f"{mode} verification requires a design")
    design_source = Path(design).resolve(strict=True)
    selected = load_design(design_source)
    manifest = load(repository)
    if manifest.target != selected.name:
        raise ValueError("OOT and selected design targets differ")
    checker = None
    if mode == "image":
        adapter = image_adapter(repository, selected)
        checker = getattr(adapter, "check", None)
        if not callable(checker):
            raise ValueError("the OOT image adapter must provide an independent check entry point")
        receipt_dir = getattr(adapter, "CHECK_DIRECTORY", "device")
        if (not isinstance(receipt_dir, str) or receipt_dir in ("", ".", "..", "compiled", "linked.mlir")
                or Path(receipt_dir).name != receipt_dir):
            raise ValueError("the image adapter's check directory must be a local directory name")

    tensors = load_program(capture.path, program, io_only=True)
    inputs = [tensor.tobytes() for tensor in tensors.arguments]
    goldens = [tensor.tobytes() for tensor in tensors.goldens]
    out.mkdir(parents=True)
    context = out / "context.json"
    compile_context = hooks.context(
        hooks.load(repository, manifest),
        recipe=hooks.recipe_of(capture.path),
        designs={selected.name: str(design_source)},
    )
    write_pretty_json(context, compile_context)
    arms = {}
    for name, interface in variants.items():
        destination = out / name
        if mode == "image":
            compiled = destination / "compiled"
            probe.compile(repository, interface, compiled, context=context, design=design_source, timeout_s=timeout_s)
            emit_image_call(interface, compiled / "compile.json", destination / "linked.mlir", design=selected)
            receipt = checker(compiled, inputs, goldens, destination / receipt_dir, **(platform or {}))
            if receipt.get("passed") is not True:
                raise ValueError(f"{name}: device output or memory guard check failed")
            arms[name] = receipt
            continue

        module = ir.parse(interface.read_text())
        verifier = verify_placed if UNITS in module.attributes else verify_interface
        verifier(module, [selected])
        receipt = probe.compile(repository, interface, destination, context=context, through="tile",
                                timeout_s=timeout_s)
        tile, = [destination / stage["ir"] for stage in receipt["stages"] if stage["level"] == "tile"]
        entry = ir.entry_function(module).sym_name.data
        outputs = run_program(repository, tile, entry, inputs)
        result = []
        for index, (value, golden, tensor) in enumerate(zip(outputs, goldens, tensors.goldens, strict=True)):
            if value != golden:
                raise ValueError(f"{name}: result {index} differs from the PyTorch golden")
            path = destination / f"result-{index}.bin"
            path.write_bytes(value)
            result.append({"path": path.relative_to(out).as_posix(), "elements": tensor.size, "sha256": sha256_file(path)})
        arms[name] = {"interface_sha256": sha256_file(interface), "tile": tile.relative_to(out).as_posix(),
                      "outputs": result}
    write_pretty_json(out / ("virtual-trial.json" if mode == "tile" else "verification.json"), arms)
    return arms
