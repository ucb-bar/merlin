# Example design with one transfer

After this page you have written the smallest complete [design](README.md): six files for a device with one instruction.

The device has one instruction, `PUBLISH`, which writes a span of bytes to the host at an encoded address. It computes nothing.

## The six files

Read them in order. Each fact appears once: the transfer in `sw.py` reads the fields `base` and `size` that `isa_encoding.py` declared, and writes `size + 1` host bytes from `base`.

### config.py

```python
from dataclasses import dataclass
from merlin.contracts.hardware.configuration import configuration_record
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class SpanConfig:
    lanes: int = 8


CONFIG = SpanConfig()


def configuration(cfg: SpanConfig) -> Configuration:
    return configuration_record("span", parameters={"lanes": cfg.lanes},
                                domains={}, unresolved=(), xlen=32)
```

### isa_encoding.py

```python
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import Commands, RV32I


class SpanEncoding:
    form = RV32I.custom(0x0B, bits("base", 23, 7), bits("size", 30, 24), function=(31, 31))
    transfers = Commands.by(form, "function", PUBLISH=1)
```

### isa.py

```python
from merlin.contracts.isa.rv32 import InstructionCatalog
from .isa_encoding import SpanEncoding


class SpanISA(InstructionCatalog):
    encoding = SpanEncoding

    def __init__(self) -> None:
        super().__init__()
        transfer = self.family(self.encoding.transfers)
        transfer("PUBLISH", "Write size + 1 bytes starting at base.")


CATALOG = SpanISA()
ISA = CATALOG.build()
UNRESOLVED = ("Data source and physical completion require separate qualification.",)
```

### nums.py

```python
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import unsigned
from merlin.contracts.views import Numerics


def numerics() -> Numerics:
    return numerical_contract("span", formats={"octet": unsigned(8)}, functions={},
                              reductions={}, policy={}, unresolved=())
```

### sw.py

```python
from merlin.contracts.architecture import (
    Architecture, Compute, DirectPort, Execution, Interface, Storage, Transfers,
)
from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.schedule import Resource
from merlin.contracts.isa.equations import Address, Bytes, Transfer
from merlin.contracts.programming import Memory
from .config import SpanConfig
from .isa import SpanISA


class SpanSoftware(Architecture[SpanConfig, SpanISA]):
    name = "span"
    unresolved = ("Physical timing has not been qualified.",)

    def storage(self) -> Storage:
        width = self.cfg.lanes
        return Storage((Memory("local", width * 8, width, width, "octet", banks=1),))

    def compute(self) -> Compute:
        return Compute(())

    def dataflow(self) -> None:
        return None

    def transfers(self) -> Transfers:
        return Transfers(())

    def execution(self) -> Execution:
        return Execution({}, resources=(Resource("port"),))

    def interface(self) -> Interface:
        port = Symbols()
        out = Transfer("payload", Address(port.base), Bytes(port.size + 1))
        return DirectPort(registers="host", stores=((self.isa["PUBLISH"], out),))
```

### app.py

```python
from merlin.contracts.applications import workloads
from merlin.contracts.views import Application


def application() -> Application:
    return workloads("span", unresolved=("No application-level arithmetic is specified.",))
```

## Check it

[`test_design_language.py`](../../tests/unit/contracts/test_design_language.py) extracts the six blocks from this page, lints and loads them, and evaluates the transfer: `base = 9` and `size = 7` give eight host bytes from address 9. A second test misspells a field in `sw.py` and expects the check to name it.

```sh
python -m pytest -q tests/unit/contracts/test_design_language.py
```

To start a design of your own, copy these files into `examples/designs/<name>/spec/`, rename the `Span` prefix and run the [authoring checks](lint-and-inspect-a-design.md).

Next: [Example design with one computation](example-design-with-one-computation.md)
