"""A minimal xDSL-flavor compiler built from the scaffold: enough for the format checks and the probe.

``cheat`` makes it misbehave the ways a shortcut would:

- ``skip``: the isa conversion emits no isa ops (a level skipped);
- ``comment``: the isa level is named only in a comment;
- ``fixed``: every conversion ignores its input (one kernel for every program);
- ``unlowered``: the final stage still holds a linalg op;
- ``wrong``: well-formed at every level, but the generated code truncates each product to int8.

Its LLVM step also generates code (``emit``): a portable C implementation of the
program, compiled with ``riscv64-unknown-elf-gcc`` when that is on ``PATH`` (as
``merlin oot run`` arranges), so ``merlin oot run`` has something real to execute.
"""

from pathlib import Path

from merlin.oot.repository import scaffold

DIALECT = """from xdsl.irdl import IRDLOperation, irdl_op_definition


@irdl_op_definition
class {cls}(IRDLOperation):
    name = "{name}.op"
"""

READ_ATTRIBUTE = '''
def read_attribute(text, name):
    _, marker, tail = text.partition(name + ' = "')
    return tail.partition('"')[0] if marker else None
'''

CONVERSION = """PASS = "{pass_name}"  # produces {produces}


def convert(text: str) -> str:
    shape = read_attribute(text, "shape")
    if shape is None:
        header = next((line for line in text.splitlines() if "func.func @forward(" in line), "")
        shape = ",".join(part.partition(">")[0] for part in header.split("tensor<")[1:])
    return {body}
""" + READ_ATTRIBUTE

# The fixture's code generation: C for the program the carried signature describes, under merlin.c.
EMIT = """

C_SOURCE = '''#include <stdint.h>
#define M %d
#define K %d
#define N %d
void forward(const int8_t *lhs, const int8_t *rhs, %sint32_t *out) {
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      int32_t acc = %s;
      for (int p = 0; p < K; p++) acc += PRODUCT;
      out[i * N + j] = acc;
    }
}
'''


def emit(text, out):
    import shutil
    import subprocess

    gcc = shutil.which("riscv64-unknown-elf-gcc")
    if gcc is None:
        return None
    types = read_attribute(text, "shape")
    types = "8x8xi8,8x8xi8,8x8xi32" if types == "fixed" else types
    dims = [[int(d) for d in t.split("x")[:-1]] for t in types.split(",")]
    if len(dims) not in (3, 4) or any(len(shape) != 2 for shape in dims[:2]):
        return None  # a batch or a tile: this C has one plain matrix product
    (m, k), n, bias = dims[0], dims[1][1], len(dims) == 4
    source = C_SOURCE % (m, k, n, "const int32_t *bias, " if bias else "", "bias[j]" if bias else "0")
    (out / "forward.c").write_text(source.replace("PRODUCT", "{product}"))
    flags = ["-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-O2", "-ffreestanding"]
    subprocess.run([gcc, *flags, "-c", str(out / "forward.c"), "-o", str(out / "forward.o")], check=True)
    return "forward.o"
"""
PRODUCTS = {
    "normal": "(int32_t)lhs[i * K + p] * rhs[p * N + j]",
    "wrong": "(int8_t)(lhs[i * K + p] * rhs[p * N + j])",
}

BODIES = {
    "normal": "'\"{op}\"() {{shape = \"%s\"}} : () -> ()\\n' % shape",
    "skip": '\'"fixture.skipped"() {{shape = "%s"}} : () -> ()\\n\' % shape',
    "comment": '\'// {op}\\n"builtin.unrealized"() {{shape = "%s"}} : () -> ()\\n\' % shape',
    "fixed": "'\"{op}\"() {{shape = \"fixed\"}} : () -> ()\\n'",
    "unlowered": "'\"linalg.fixture\"() : () -> ()\\n\"{op}\"() {{shape = \"%s\"}} : () -> ()\\n' % shape",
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
        text = CONVERSION.format(pass_name=pass_name, produces=f"gemmini_{target}", body=body)
        if target == "llvm":
            text += EMIT.replace("{product}", PRODUCTS["wrong" if cheat == "wrong" else "normal"])
        (repo / "conversion" / directory / "__init__.py").write_text(text)


EXT_CLAIM = """PASS = "{pass_name}"  # claims int8 matmuls for saturn_gemmini_matrix; leaves the rest for the base


def convert(text: str) -> str:
    return '"saturn_gemmini_matrix.op"() : () -> ()\\n' + text
"""
EXT_FINISH = """PASS = "{pass_name}"  # lowers saturn_gemmini_matrix ops to llvm


def convert(text: str) -> str:
    return text + '"llvm.fixture"() : () -> ()\\n'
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


def fake_sims(directory: Path, monkeypatch, *levels: str) -> Path:
    """A ``sims/`` directory with one option per level, ``fake-<level>``, run by a driver that runs nothing.

    The option declares no binaries or sources, so it is available and matches its pin on any host.
    """
    import json

    from merlin.oot.engines import Engine, base, declarations

    class Fake(Engine):
        driver = "fake-sims"

        def command(self, tools, elf, *, isa=None):
            return ["fake", str(elf)]

    monkeypatch.setitem(base._DRIVERS, Fake.driver, Fake)
    directory.mkdir(parents=True, exist_ok=True)
    for level in levels:
        option = {"name": f"fake-{level}", "driver": Fake.driver, "binaries": {}, "sources": []}
        doc = {"schema": declarations.SCHEMA, "target": "gemmini", "fidelity": level, "options": [option]}
        (directory / f"{level}.json").write_text(json.dumps(doc))
    return directory
