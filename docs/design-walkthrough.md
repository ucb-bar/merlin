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
from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.schedule import Resource
from merlin.contracts.isa.effects import binding, footprint
from merlin.contracts.isa.equations import Address, Bytes, Transfer
from merlin.contracts.programming import Memory, SoftwareTarget
from merlin.contracts.views import Record
from .config import SpanConfig
from .isa import SpanISA


def target(cfg: SpanConfig, isa: SpanISA) -> SoftwareTarget:
    local = Memory("local", cfg.lanes * 8, cfg.lanes, cfg.lanes, "octet", banks=1)
    return SoftwareTarget("span", isa, memories=(local,), dot=(), movers=(),
                          resources=(Resource("port"),), programming={}, unresolved=())


def traffic(cfg: SpanConfig, isa: SpanISA) -> Record:
    port = Symbols()
    out = Transfer("payload", Address(port.base), Bytes(port.size + 1))
    return binding(host_registers="host", roles={"store": ["PUBLISH"]},
                   command_effects={}, memory_reads={}, memory_writes={"PUBLISH": footprint(out.record())})
```

### app.py

```python
from merlin.contracts.applications import workloads
from merlin.contracts.views import Application


def application() -> Application:
    return workloads("span", matmuls=(), probes=(), acceptance={},
                     unresolved=("No application-level arithmetic is specified.",))
```
