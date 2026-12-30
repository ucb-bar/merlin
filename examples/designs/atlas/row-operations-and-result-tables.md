# Row operations and result tables

Atlas computes its unary vector functions from tables. This page shows how to check the tables and how to evaluate a row program, a fixed sequence of vector instructions such as softmax.

## The ten tables

[provenance/tables](provenance/tables) holds ten BF16 tables. Each file contains the output word for every one of the 65,536 input words, little-endian, in input order. The file name is the SHA-256 of the uncompressed words.

```sh
merlin design inspect examples/designs/atlas/spec --check-tables
```

Seven tables are standalone vector mappings. Base-two exponential, cube and base-two logarithm are internal operations of the ISA. [nums.py](spec/nums.py) declares each table and the sign behavior of square and square root. Square root gives 1 for either sign of 1. Treat that as the hardware operation: a compiler that rewrites a square root of the source language into it needs a proof about the input domain.

The words come from [penguin-perfmodel](https://github.com/ucb-ee194-tapeout/penguin-perfmodel), the performance model of Atlas, run with the arithmetic of the RTL. [provenance/sources.json](provenance/sources.json) pins the revision, and [a test](../../../tests/integration/contracts/test_native_command_probes.py) replays all words.

## Evaluate a row program

```python
import numpy as np
from merlin.contracts import load_design
from merlin.verification.row_programs import RowPrograms

rows = RowPrograms(load_design("examples/designs/atlas/spec"))
evaluate = rows.evaluate

x = np.array([[0, -0., -1000, -np.inf]], dtype=np.float32)
assert evaluate("softmax", x).tolist() == [[0x3f00, 0x3f00, 0, 0]]
```

`evaluate` accepts FP32 values or raw BF16 words and returns BF16 words. The two zeros share the result evenly and the two large negative inputs give zero.

| Row program | Extra operands | Note |
|---|---|---|
| `softmax` | None | |
| `sigmoid`, `silu` | None | Subtract the input from zero, floor at -128, apply `VEXP`, add one and take the reciprocal. SiLU multiplies this gate by the input |
| `gelu_tanh` | None | Serves both GELU approximations. The cube takes two multiplies |
| `layer_norm`, `rms_norm` | `epsilon` | Pass the exported `epsilon` |
| `residual_add` | `residual` | Pass raw BF16 tiles of one shape. It reuses the truncating `bias` mapping with two tile inputs to `VADD_BF16` |
| `phase` | `frequencies` | The angle of a sinusoidal embedding. `VMUL` rounds both operands before it multiplies |

For a sinusoidal embedding, compute the angle once and pass its words to the tables:

```python
angle = evaluate("phase", steps, frequencies=freq)
sin, cos = evaluate("sin", angle), evaluate("cos", angle)
```

`row_programs` in the software file lists the inputs and the ordered instructions of each program. For a row that does not fill one tile, `rows.span(program, width)` builds the program for that width from the same stages. Each reduction produces one BF16 word per register pair and then reduces the partials.

Inspection also lists what a whole model still lacks. A missing checkpoint, sample list or acceptance bound blocks model scoring.

## Compare with atlas-torchao

[atlas-torchao](https://github.com/ucb-ee290c/atlas-torchao) is the PyTorch reference of the Atlas arithmetic. Check out its commit `eea3fae`, initialize its reference submodules and put its `src` on `PYTHONPATH`. Then compare every word:

```sh
python tests/integration/contracts/check_lane_tables.py
```

The two sources agree except for sine and cosine, where atlas-torchao differs on 1,024 encodings per table from magnitude 65,536 up. The design keeps the Penguin words for both. The check pins the differences exactly.
