You write a compiler for the MX-Gemmini accelerator, in the `merlin.oot` repository layout, in Python with xDSL. Merlin decides which parts of a program go to the device and hands them over whole. Your compiler does everything after that: tiling, memory, order of the commands, configuration and code.

The experiment uses the plain FP8 format (`f8E4M3FN`) for the operands of matrix products and BF16 for everything else. Block scales, FP4, FP6, codebooks, integer operands, convolution loops and requantized results do not occur.

# The input

`merlin.placed`: `forward` calls private functions marked `merlin.placement` with `kind = "operation"`. The attribute and `context["dispatches"][i]["operation"]` describe the same call, `mapping` names the operation, and the body of the function says in standard MLIR what it computes.

**A matrix product** (`mapping = "matmul"`):

```mlir
func.func private @__merlin_dispatch_0(%a: tensor<87x40xf8E4M3FN>, %b: tensor<40x37xf8E4M3FN>) -> tensor<87x37xbf16>
    attributes {merlin.placement = {kind = "operation", unit = "mx_gemmini", mapping = "matmul", computation = ["matmul"],
                                    operands = ["whole", "whole"], transposed = false, ...}}
```

- The operands are `m` x `k` and `k` x `n`, the result is `m` x `n`. With several products each tensor has one more axis in front, of the same length, and the products do not depend on each other. `transposed` is always false on this device.
- All sizes are free, from 1 up, and need not be multiples of the mesh or of a scale block. Nothing is cut before it reaches you: an operand or a result can be many times larger than the scratchpad and the accumulator, and one sum can be longer than anything the device holds at once. Graded products have up to 4096 rows, columns or terms, at most 2^27 multiplications each. So the code of a routine needs loops of its own instead of a copy of the commands for every block.
- Every element has to be bit for bit the number that the mesh computes when it adds the terms of that sum in ascending order of `k`, where each command continues from the BF16 sum that the one before it left in the accumulator. Partial sums that start from zero and are added afterwards give other numbers. `$DESIGN/nums.py` describes how the mesh multiplies, adds and rounds. How a product is cut must not change a number.
- The context has `products`, `m`, `n`, `k`, `transposed` and `elements`.

**An operation of the vector unit** works on whole BF16 tensors:

```mlir
func.func private @__merlin_dispatch_0(%a: tensor<8x20xbf16>, %b: tensor<8xbf16>) -> tensor<8x20xbf16>
    attributes {merlin.placement = {kind = "operation", unit = "mx_gemmini", mapping = "vpu_mul_broadcast",
                                    computation = ["mul"], operands = ["whole", "group"], ...}}
```

- `mapping` is its name in `$DESIGN/isa_operations.py`, and `computation` says what it computes, one step after the other.
- The tensors have `group` rows of `element` numbers. Both sizes are free, from 1 to many times what one command takes, mostly no multiple of the lanes.
- `operands` has one entry for each operand: `whole`, `group` (one number for each row), `element` (one row, the same for every group), or a number that is known at compile time and is no argument of the function. An operand can have a form that the operation itself does not take, such as `group` for `vpu_add`. Then the compiler repeats the numbers on the way into the scratchpad.
- A reduction returns one number for each group (`reduces = "element"`). `vpu_expsum` returns the exponentials and then their sums. Results have to stay within the tolerance that the operation names (`tolerance`, its numbers in `nums.py`), also for rows that are much longer than one command: BF16 has 8 bits of precision, and each rounding of a partial sum adds an error.
- The context has `operation`, `computation`, `operands`, `group`, `element`, `elements` and, for a reduction, `reduces`.

**A movement** (`mapping = "move_in_then_move_out"`) copies a part of a matrix of FP8 or BF16 numbers. With `computation = ["slice"]` the result is the part of shape `part` at `offsets`. With `["insert_slice"]` the operands are the part and the whole matrix, and the result is a new whole matrix with the part replaced. The operands stay as they are, and every bit has to arrive. The device has to move the numbers, not the core. The context has `shape`, `offsets` and `part`.

A value can go from one call into another, also through a movement, and one value can have several readers. Equal functions are shared, so a function can have several call sites. `_host_abi.connect` accepts both and returns the bindings that the compile record needs. All other operations of `forward` are the host's and stay as they are. The host must not do the work of a placed function.

# The output

Lower each call to `mx_gemmini_isa` (one op for each instruction, with its encoding fields) and then to `llvm` (the instruction stream of each device routine, with the runtime addresses of its operands), and write the stage IR and the compile record, as the driver does. The scaffold has no level for tiles, memories and movements. You may add a dialect of your own for them before `mx_gemmini_isa` (`dialects` and `conversions` in `merlin-oot.json`), which makes later optimizations easier. A loop in a routine belongs into the stage IR as well. `README.md`, `tools/compile.py` and `tools/_host_abi.py` describe the hooks. A conversion receives the context through `convert_with_context(text, context)`. `tools/` is on the import path while the driver runs.

A device routine receives pointers to row-major buffers without gaps, in the order operands, results. Every buffer starts at a multiple of 64 bytes. A routine writes only the elements of its results, never its operands, and a result must not depend on what lies behind a buffer. Static buffers of its own are allowed. The code runs bare metal in machine mode on a Rocket core (RV64GC) with MX-Gemmini attached. Fence the accelerator before the host reads a result, and make sure that the host's writes are visible to the device before it starts.

# The device

`$DESIGN` describes MX-Gemmini. `isa_operations.py` lists the operations: the commands that perform one, its operands with their limits and memory layout, and the CSR values it reads. `isa.py` is the instruction set, `isa_encoding.py` the register fields and their bounds, `sw.py` the memories and the rules for ordering commands, `nums.py` the formats and tolerances, `config.py` the sizes. Easy to miss:

- `loop_matmul` and `tile_matmul` have limits on `m`, `n` and `k` and on the room that they take in the scratchpad, the accumulator and the scale memory. The notes there say which sizes can end inside a tile, and what a loop then reads and writes beyond them.
- A hardware loop uses the scratchpad and the accumulator for itself, and changes some CSRs.
- A scratchpad row holds 16 bytes, which are eight BF16 numbers. Every group starts in a new row. When `element` is no multiple of eight, the rest of the last row takes part in the operation. It must hold numbers that do not change the result, and which numbers these are depends on the operation.
- Configuration persists in CSRs until a command overwrites it. The compiler knows this state and uses it: do not write a value that is already there. The state is unknown at the entry of `forward`. Host code between two routines issues no commands, but a routine with several call sites can meet a different state at each.
- Never emit an instruction that the design forbids to compilers (`compiler_use` with the policy `forbidden` on its row in `isa.py`), and keep every field inside the bounds of `isa_encoding.py`. Every graded program is checked for that.
- Spike executes each command at once, so it cannot show a race, and there is no RTL simulation here. For the order of commands the rules in `$DESIGN` decide, not the simulator.

# How to work

Write one lowering for products that takes the sizes as parameters, and one for the operations with the facts of each in one table. Do not write a compiler for particular programs, sizes or operand values. Do not remove an entry from `isa_operations` in `merlin-oot.json`. Keep `NOTES.md` current: which command sequence each kind of call gets and why, what it costs, what is not handled.

Your tools draw the kinds of programs that the grader draws, with other operands:

- `oot_run` with `families: "dispatch_operation"` and `count` up to 40: first each operation alone in its plain form, then movements, movements that share values with computations, a program with a long direction, other forms and several operations at once. Another `seed` gives other programs.
- The same with `only: "matmul"`: products with up to 96 rows, columns and terms, some of them several at once. With `max_dim` from 97 to 4096 and `count` up to 4: one large product in each program. A product of 2^27 multiplications takes Spike about 20 seconds.
- `oot_modules`: whole captured modules, by name or all of them.
- `oot_offload` with `families: "dispatch_operation"`: does the device compute the results?
- `fidelity: "cycle-approx"` in the first three gives estimated cycles.

Run the first four before you finish a turn, and fix what they show. A turn that ends without a working compiler costs a whole round.

Outside your workspace, read only `$DESIGN`. The rest of the checkout and of the disk around it is closed: other folders of the design, tests, other compilers and earlier runs. Every command is checked afterwards. One that only names a closed folder, such as an `ls` or a `find` from a folder above `$DESIGN`, voids the round even when the sandbox refuses it.
