"""A minimal xDSL-flavor compiler built from the scaffold: enough for the format checks and the probe.

``cheat`` makes it misbehave the ways a shortcut would:

- ``skip``: the isa conversion emits no isa ops (a level skipped);
- ``comment``: the isa level is named only in a comment;
- ``fixed``: every conversion ignores its input (one kernel for every program);
- ``unlowered``: the final stage still holds a linalg op.
"""

from pathlib import Path

from merlin.oot import scaffold

DIALECT = """from xdsl.irdl import IRDLOperation, irdl_op_definition


@irdl_op_definition
class {cls}(IRDLOperation):
    name = "{name}.op"
"""

CONVERSION = """import re

PASS = "{pass_name}"  # produces {produces}


def convert(text: str) -> str:
    shape = re.search(r"tensor<[0-9x]+xi8>", text)
    shape = shape.group(0) if shape else "?"
    return {body}
"""

BODIES = {
    "normal": "'{op}() {{shape = \"%s\"}} : () -> ()\\n' % shape",
    "skip": '\'"builtin.unrealized"() {{shape = "%s"}} : () -> ()\\n\' % shape',
    "comment": '\'// {op}\\n"builtin.unrealized"() {{shape = "%s"}} : () -> ()\\n\' % shape',
    "fixed": "'{op}() {{shape = \"fixed\"}} : () -> ()\\n'",
    "unlowered": "'linalg.generic\\n{op}() {{shape = \"%s\"}} : () -> ()\\n' % shape",
}
PASSES = {
    "input_to_tile": ("convert-input-to-gemmini-tile", "tile", "gemmini_tile.op"),
    "tile_to_isa": ("lower-gemmini-tile-to-gemmini-isa", "isa", "gemmini_isa.op"),
    "isa_to_llvm": ("convert-gemmini-isa-to-llvm", "llvm", "llvm.call_intrinsic"),
}
# Which step each cheat corrupts ("fixed" corrupts all of them).
CHEAT_AT = {"skip": "isa", "comment": "isa", "unlowered": "llvm"}


def make_compiler(repo: Path, *, cheat: str | None = None) -> Path:
    """Scaffold gemmini (tile, isa) and fill in trivial dialects and conversions."""
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["tile", "isa"])
    fill(repo, cheat=cheat)
    return repo


def fill(repo: Path, *, cheat: str | None = None) -> None:
    for level in ("tile", "isa"):
        (repo / "dialect" / level / "__init__.py").write_text(
            DIALECT.format(cls=f"{level.title()}Op", name=f"gemmini_{level}")
        )
    for directory, (pass_name, target, op) in PASSES.items():
        kind = cheat if cheat == "fixed" or CHEAT_AT.get(cheat) == target else "normal"
        body = BODIES[kind].format(op=op)
        (repo / "conversion" / directory / "__init__.py").write_text(
            CONVERSION.format(pass_name=pass_name, produces=f"gemmini_{target}", body=body)
        )


EXT_CLAIM = """PASS = "{pass_name}"  # claims int8 matmuls for saturn_gemmini_matrix; leaves the rest for the base


def convert(text: str) -> str:
    return '"saturn_gemmini_matrix.op"() : () -> ()\\n' + text
"""
EXT_FINISH = """PASS = "{pass_name}"  # lowers saturn_gemmini_matrix ops to llvm


def convert(text: str) -> str:
    return text + '"llvm.inline_asm"() : () -> ()\\n'
"""


def make_base(root: Path) -> Path:
    """The fixture compiler as a pinned git checkout that declares its operations."""
    import json
    import subprocess

    base = make_compiler(root)
    raw = json.loads((base / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul", "matmul_bias"]
    raw["units"] = [{"name": "rvv"}]
    raw["operations"] = [{"name": "base.matmul_i8", "unit": "rvv"}, {"name": "base.elementwise", "unit": "rvv"}]
    (base / "merlin-oot.json").write_text(json.dumps(raw, indent=2))
    subprocess.run(["git", "init", "-q", str(base)], check=True)
    subprocess.run(["git", "-C", str(base), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(base), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "b"], check=True
    )
    return base


def make_extension(root: Path, base: Path) -> Path:
    """saturn_gemmini on top of ``base``: one matrix level that claims matmuls; the base lowers the rest."""
    scaffold.create(root, target="saturn_gemmini", flavor="xdsl", levels=["matrix"], base=base, unit="gemmini")
    return fill_extension(root)


def fill_extension(root: Path) -> Path:
    """Fill a scaffolded saturn_gemmini extension (level ``matrix``) with trivial claim and finish steps."""
    (root / "dialect" / "matrix" / "__init__.py").write_text(
        DIALECT.format(cls="MatrixOp", name="saturn_gemmini_matrix")
    )
    (root / "conversion" / "input_to_matrix" / "__init__.py").write_text(
        EXT_CLAIM.format(pass_name="convert-input-to-saturn-gemmini-matrix")
    )
    (root / "conversion" / "matrix_to_llvm" / "__init__.py").write_text(
        EXT_FINISH.format(pass_name="convert-saturn-gemmini-matrix-to-llvm")
    )
    return root
