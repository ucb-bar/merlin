# Example design with one computation

After this page you have written a design whose one instruction **computes a tensor**, and matched a PyTorch program against it.

The device computes the largest signed byte in each row of a local buffer. One lane per column or a serial scan would give the same answer, so the equation leaves the implementation open. This teaching device has no simulator: the checks start with data in local storage and end with the local result.

```text
samples [5, 13]   ── PEAK ──►   maxima [5]
                      │
              y[i] = max x[i, k]
                      k
```

## The six files

The fixture [`compute_spec.py`](../../tests/fixtures/compute_spec.py) extracts the six blocks below into `crest/spec/`, so what you read is what runs.

### config.py

```python
from dataclasses import dataclass
from merlin.contracts.hardware.configuration import configuration_record
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class CrestConfig:
    rows: int = 5
    columns: int = 13


CONFIG = CrestConfig()


def configuration(cfg: CrestConfig) -> Configuration:
    return configuration_record(
        "crest", parameters={"rows": cfg.rows, "columns": cfg.columns},
        domains={}, unresolved=(), xlen=32,
    )
```

### isa_encoding.py

```python
from merlin.contracts.isa.rv32 import Commands, RV32I


class CrestEncoding:
    control = RV32I.custom(0x0B, function=(31, 7))
    operations = Commands.by(control, "function", PEAK=1)
```

### isa.py

```python
from merlin.contracts.isa.operands import family
from merlin.contracts.isa.rv32 import InstructionCatalog
from .isa_encoding import CrestEncoding


class CrestISA(InstructionCatalog, encoding=CrestEncoding):
    @family
    def operations(self, op: type[CrestEncoding]) -> None:
        issue = self.family(op.operations)
        self.peak = issue("PEAK", "Read samples and replace all maxima.")


UNRESOLVED = ("Host transfers and physical completion are unspecified.",)
```

### nums.py

```python
from merlin.contracts.indexed import Axis, Equation, Tensor, max_over
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.views import Numerics
from .config import CrestConfig


def row_maximum(cfg: CrestConfig) -> Equation:
    i = Axis("row", cfg.rows)
    k = Axis("column", cfg.columns)
    x = Tensor("x", (cfg.rows, cfg.columns), "int8")
    y = Tensor("y", (cfg.rows,), "int8")
    return Equation(y[i], max_over(k, x[i, k]), "exact")


def numerics() -> Numerics:
    return numerical_contract("crest", formats={"byte": signed(8)}, functions={},
                              reductions={}, policy={}, unresolved=())
```

`row_maximum` is an [indexed equation](../02-indexed-equations/README.md). `y[i]` names the axis that remains and `max_over(k, ...)` the axis that disappears. No initial value appears, on purpose: the maximum of signed bytes must not start from zero.

### sw.py

```python
from merlin.contracts.architecture import (
    Architecture, Compute, DirectPort, Execution, Interface, Storage, Transfers,
)
from merlin.contracts.dataflow import Dataflow, dataflow
from merlin.contracts.kernels import Kernel
from merlin.contracts.programming import Memory
from .config import CrestConfig
from .isa import CrestISA
from .nums import row_maximum


class CrestSoftware(Architecture[CrestConfig, CrestISA]):
    name = "crest"
    unresolved = ("Physical timing has not been qualified.",)

    def storage(self) -> Storage:
        rows, width = self.cfg.rows, self.cfg.columns
        samples = Memory("samples", rows * width, width, width, "byte", banks=1)
        maxima = Memory("maxima", rows, 1, 1, "byte", banks=1)
        return Storage((samples, maxima))

    def compute(self) -> Compute:
        peak = Kernel("row_peak", row_maximum(self.cfg), self.isa.peak.name,
                      inputs=("samples",), output="maxima")
        return Compute(indexed=(peak,))

    def dataflow(self) -> Dataflow:
        peak, = self.engines.indexed
        return dataflow(peak.engine("reducer"))

    def transfers(self) -> Transfers:
        return Transfers(())

    def execution(self) -> Execution:
        return Execution({})

    def interface(self) -> Interface:
        return DirectPort(registers="host")
```

The `Kernel` is the mapping: it connects the equation and the two memories to the instruction. `dataflow()` assigns it to an engine named `reducer`.

### app.py

```python
from merlin.contracts.applications import workloads
from merlin.contracts.views import Application


def application() -> Application:
    return workloads("crest", unresolved=("No application has been qualified.",))
```

## Run the example

Run this from the repository root with PyTorch and model2MLIR installed. The fixture assembles the design and writes a [snapshot](load-and-export-a-design.md#export-a-snapshot), which the commands then read.

```sh
out=out/tools/testgen/compute-guide
python -m tests.fixtures.compute_spec "$out"
spec="$out/snapshot"
merlin design support "$spec" --out "$out/support"
case_dir="$out/support/tests/case-000"
merlin design match "$spec" "$case_dir/program.pt2" \
    --out "$out/matches.json" --egraph "$out/egraph.mlir"
MERLIN_DESIGN_SPEC="$spec" python -m pytest -q "$out/support/tests/test_support.py"
```

`support` worked out from the equation alone that the matching PyTorch call is `torch.amax`:

```sh
$ jq -c '.cases[0] | {overload, mapping, status}' "$out/support/support.json"
{"overload":"aten.amax.default","mapping":"row_peak","status":"checked"}
$ jq -c '.extraction.frontier[0].cost' "$out/matches.json"
{"boundary_bytes":70,"dispatches":1,"reserved_bytes":{"maxima":5,"samples":65}}
```

The match is one dispatch with 65 bytes of samples and 5 bytes of maxima. In the case directory, `program.mlir` shows a `linalg.reduce` that starts from −128 and uses `arith.maxsi`. The generator fills the first row of its input with −128, so a maximum seeded with zero fails on real data.

Next: [Load and export a design](load-and-export-a-design.md)
