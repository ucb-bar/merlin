"""Run generated machine fixtures through registered xDSL and native dialects."""

import importlib.util
import subprocess
from pathlib import Path


def _load_machine(path: Path):
    from xdsl.context import Context
    from xdsl.dialects.builtin import Builtin

    spec = importlib.util.spec_from_file_location("generated_machine", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(module.Machine)
    return module, ctx


def check(directory: Path, native=None):
    from xdsl.parser import Parser
    from xdsl.utils.exceptions import VerifyException

    module, ctx = _load_machine(directory / "dialect/isa/machine.py")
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


def test_machine():
    import os
    check(Path(__file__).resolve().parents[2], os.environ.get('MACHINE_OPT'))
