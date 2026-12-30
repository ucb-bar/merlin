# A six-file design from scratch

This deliberately small teaching device has one instruction. PUBLISH exports a span
of bytes at an encoded address. Its address space has no matrix mapping. The
example tests the hardware interface and makes no claim about physical timing or
numerical implementation. The regression suite assembles the code blocks below
as an independent package and checks a concrete transfer.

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
    def __init__(self) -> None:
        super().__init__()
        transfer = self.family(SpanEncoding.transfers)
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

    def storage(self) -> Storage:
        width = self.cfg.lanes
        return Storage((Memory("local", width * 8, width, width, "octet", banks=1),))

    def compute(self) -> Compute:
        return Compute(())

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
    return workloads("span", matmuls=(), probes=(), acceptance={},
                     unresolved=("No application-level arithmetic is specified.",))
```
