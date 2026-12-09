"""Run generated machine fixtures through registered xDSL and native dialects."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path


def check_generated(directory, build, *, mlir_dir=None, command=None):
    """Check a generated ISA and tile dialect with the available toolchains.

    An optional command wrapper can retain build and test logs for a caller.
    """
    from merlin.common import paths

    directory, build = Path(directory).resolve(), Path(build).resolve()
    if command is None:
        def command(_label, *args):
            return subprocess.run(args, check=True)

    native = None
    fixtures = directory / "tests/tile"
    mlir_dir = mlir_dir or paths.mlir_dir()
    if mlir_dir and shutil.which("cmake") and shutil.which("ninja"):
        command("configure", "cmake", "-G", "Ninja", "-S", directory / "dialect/isa",
                "-B", build, f"-DMLIR_DIR={mlir_dir}")
        command("build", "cmake", "--build", build, "--parallel", "2")
        native = build / "machine-opt"
        for fixture in sorted(fixtures.glob("*.mlir")):
            command(f"type-{fixture.stem}", build / "tile-opt", fixture)
    report = check(directory, native=native)
    if fixtures.is_dir():
        command("tile", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", fixtures)
    report["tile_witnesses"] = sum(1 for _ in fixtures.glob("*.mlir"))
    return report


def check(directory: Path, native=None):
    from xdsl.context import Context
    from xdsl.dialects.builtin import Builtin
    from xdsl.parser import Parser
    from xdsl.utils.exceptions import VerifyException

    spec = importlib.util.spec_from_file_location(
        "generated_machine", directory / "dialect/isa/machine.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(module.Machine)
    fixture = directory / "tests/machine/all.mlir"
    ir = Parser(ctx, fixture.read_text()).parse_module()
    ir.verify()
    stream = directory / "tests/machine/stream.mlir"
    if stream.is_file():
        checked = Parser(ctx, stream.read_text()).parse_module()
        module.verify_stream(checked, module.catalog)
        if native:
            result = subprocess.run([native, "--encode", stream], capture_output=True, text=True, check=True)
            expected = [" ".join([op.name, *map(str, op.encoded().values())])
                        for op in checked.body.block.ops if op.name != module.Machine.name + ".start"]
            if result.stdout.splitlines() != expected:
                raise ValueError("native and xDSL stream encodings differ")
    commands = []
    for op in ir.body.block.ops:
        commands.append(" ".join([op.name, *map(str, op.encoded().values())]))
    flag = "--encode-words" if "stream_rules" in module.catalog else "--encode"
    if native:
        result = subprocess.run(
            [native, flag, fixture], capture_output=True, text=True, check=True
        )
        if commands != result.stdout.splitlines():
            raise ValueError("native and xDSL machine encodings differ")
    accepted, rejected = [], []
    for name, op in module.catalog["operations"].items():
        attrs = op["attributes"]
        base = {k: lo + (-lo % step) for k, (lo, hi, step, *_) in attrs.items()}
        for key, (lo, hi, step, *_) in attrs.items():
            values = {hi - hi % step}
            if hi < 2**64 - 1:
                values.add(hi + 1)
            if lo:
                values.add(lo - 1)
            if step > 1:
                values.add(base[key] + 1)
            for value in sorted(values):
                operands = dict(base, **{key: value})
                fields = ", ".join(f"{k} = {v} : ui64" for k, v in operands.items())
                line = f'"{module.Machine.name}.{name}"() {{{fields}}} : () -> ()'
                inst = Parser(ctx, line).parse_operation()
                try:
                    inst.verify()
                except VerifyException:
                    rejected.append(line)
                    if lo <= value <= hi and value % step == 0 and not op["shadow"]:
                        raise ValueError(f"unexpected refusal for {line}")
                else:
                    if not lo <= value <= hi or value % step:
                        raise ValueError(f"out-of-domain {line} verified")
                    accepted.append(
                        (
                            line,
                            " ".join([inst.name, *map(str, inst.encoded().values())]),
                        )
                    )
    if native:
        # One input file for all positive witnesses; split negative diagnostics
        # so each invalid op must independently fail verification.
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boundary.mlir"
            path.write_text(
                "module {\n" + "\n".join(line for line, _ in accepted) + "\n}"
            )
            result = subprocess.run(
                [native, flag, path], capture_output=True, text=True, check=True
            )
            if result.stdout.splitlines() != [words for _, words in accepted]:
                raise ValueError("boundary encoding mismatch")
            for line in rejected:
                path.write_text("module {\n" + line + "\n}")
                if subprocess.run([native, path], capture_output=True).returncode == 0:
                    raise ValueError(f"native accepted {line}")
    return {
        "modes": len(module.catalog["instructions"]),
        "operations": len(commands),
        "accepted_boundaries": len(accepted),
        "rejected_boundaries": len(rejected),
        "native": bool(native),
    }
