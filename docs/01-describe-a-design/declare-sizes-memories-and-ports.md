# Declare sizes, memories and ports

After this page you can write **`config.py`**: the sizes of a build, its memories, its command port and its RTL names.

The snippets come from the bundled Gemmini design, [`config.py`](../../examples/designs/gemmini/spec/config.py). A `...` marks omitted text.

## Sizes

The configuration is a frozen dataclass, and `CONFIG` selects one build. Every number another build could change goes here.

```python
@dataclass(frozen=True)
class GemminiConfig:
    mesh_dim: int = 16
    scratchpad_bytes: int = 256 * 1024
    scratchpad_banks: int = 4

CONFIG = GemminiConfig()
```

`configuration(cfg)` at the end of the file exports the sizes as data, and `domains=` lists the builds that exist. The selected value must be one of them, and the encodings follow the selected build only.

For a profile made up of positive counts, inherit `Dimensions`. Its
`configuration` method exports the fields of the selected instance.
[RVV](../../examples/designs/rvv/spec/config.py) uses this form.

```python
def configuration(cfg: RvvConfig) -> Configuration:
    return cfg.configuration("rvv", xlen=64, unresolved=())
```

## Physical memories

Declare each memory once, with its name in the RTL. `sw.py` later gives it an element width.

```python
    @property
    def scratchpad(self) -> BankedMemory:
        return BankedMemory.from_lanes(
            self.scratchpad_bytes, self.scratchpad_banks, self.mesh_dim, Element.bits, rtl="storage.ScratchpadBank.mem"
        )
```

Qualification looks for the `rtl=` name. Another memory of the same size will not confirm this one.

## The command port

`HostPort` describes a device a host drives over a bus, `WordPort` one that fetches a stream of 32-bit words.

```python
HOST = HostPort(
    port="io_cmd_bits", base=0x80000000, extensions="imafdc",
    logging=("printf", "putchar", ...), exits=("exit", "abort", "tohost_exit"),
)
```

The logging and exit symbols are assumptions about the runtime, used when Merlin lifts a binary.

## RTL pins

`CIRCT = RTL(...)` tells the extractor where to look in elaborated RTL.

```python
CIRCT = RTL(
    name="gemmini",
    top="Gemmini",
    commands=("Gemmini:io_cmd_bits_*",),
    controller=ControllerStream(modules=("LoopMatmul", "LoopConv"), ...),
)
```

Keep every argument a literal. The extractor reads this assignment without importing the file, so it cannot see a computed value.

Next: [Declare instruction encodings](declare-instruction-encodings.md)
