Build a compiler for the Gemmini accelerator, in the `merlin.oot.v1` repository layout. Your workspace is that repository, already scaffolded with two dialect levels (`tile`, `isa`) and an empty conversion chain.

The compiler must accept any program in Merlin's prepared form: a module with `func.func @forward` computing an int8 x int8 -> i32 matrix product with `linalg.generic` (or `linalg.matmul`) on tensors with static shapes, of any size. It must lower each program through both dialect levels down to the LLVM dialect, writing the IR after every step and `compile.json`, as `tools/compile.py` already does.

- `gemmini_tile`: the computation tiled to Gemmini's array and memories (load tiles into the scratchpad, compute into the accumulator, store results), with sizes taken from the design.
- `gemmini_isa`: one op per Gemmini instruction, with its encoding fields.
- `llvm`: the instruction stream as LLVM dialect, ready for code generation.

The Gemmini design description is in `$DESIGN` (`sw.py`: tiling and memories; `isa.py`: instructions and encodings; `nums.py`: arithmetic). Put fusion, global passes and selection heuristics under `global-opt/`, and say how quantized inputs are consumed in `global-opt/quantization/README.md`.

The grader checks the layout and compiles programs it draws at random, so code that handles only particular shapes or names fails.
