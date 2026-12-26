You write a compiler for the Gemmini accelerator, in the `merlin.oot` repository layout, in Python with xDSL. Merlin decides which parts of a program go to the device and hands them over whole. Your compiler does everything after that: tiling, memory, order of the commands, configuration and code.

# The input

`merlin.placed`: `forward` calls private functions marked `merlin.placement`. The attribute and `context["dispatches"][i]` describe the same call, and the body of the function says in standard MLIR what it computes. There are three kinds.

**A matrix product** (`dispatch` and its variants) has the operands `lhs` (`m` x `k`) and `rhs` (`k` x `n`) in int8, sometimes a bias (`n` numbers in int32, added to every row), and returns int32 sums, or int8 numbers after a scale.

- All sizes are free, from 1 to several hundred and not multiples of 16. One product can be larger than the accumulator and than the scratchpad. Nothing is cut before it reaches you.
- `context["dispatches"][i]["projections"]` has `operands` (which arguments are the left and the right matrix), `bias` (its argument, or null), `relu`, and `scale` (null for int32 results). A scaled result is `round(max(sum, 0 if relu) * scale)`, to the nearest number with ties to even, limited to int8.
- With a batch, both matrices have a leading axis, the products are independent, and a bias belongs to all of them. A depthwise convolution arrives as many products with a single column. A convolution arrives as a product too: the host writes out the windows of the image as rows.

**An operation** works on whole tensors:

```mlir
func.func private @__merlin_dispatch_0(%a: tensor<20x40xi8>, %b: tensor<20x40xi8>) -> tensor<20x40xi8>
    attributes {merlin.placement = {kind = "operation", unit = "gemmini", mapping = "accumulate_then_store_scaled",
                                    computation = ["add", "mul", "quantize"], operands = ["whole", "whole", 0.5 : f32], ...}}
```

- `mapping` names one or two rows of `$DESIGN/isa_operations.py`: `a_then_b` is the operation `a`, whose result `b` takes from the accumulator. `computation` lists what is computed, one step after the other. Numbers are added in int32. `quantize` rounds to the nearest int8 with ties to even.
- The tensors have `group` rows of `element` numbers, in int8 or int32. Both sizes are free, up to many times what one command takes.
- `operands` has one entry for each operand: `whole`, `group` (one number for each row), `element` (one row, the same for every group), or a number that is known at compile time and is no argument of the function. The number in a sum is an integer and can be larger than an int8.
- An operand can have a form that no command takes directly. The device can read a row again, but not one number again across a row. For that the core may write out the operand first, in the device routine.
- `store_max_pool` takes an image (`image` is batch, rows, columns, channels) with a square `window` and one stride for both axes, without padding.
- `context["dispatches"][i]["operation"]` has the facts: `operation`, `computation`, `operands`, `group`, `element`, `elements`, or `image`, `window`, `strides`.

**A movement** (`mapping = "move_in_then_move_out"`) copies a part of a matrix of int8 or int32 numbers. With `computation = ["slice"]` the result is the part of shape `part` at `offsets`. With `["insert_slice"]` the operands are the part and the whole matrix, and the result is a new whole matrix with the part replaced. The operands stay as they are. The device has to move the numbers, not the core. `context["dispatches"][i]["operation"]` has `shape`, `offsets` and `part`.

A value can go from one call into another, also through a movement, and one value can have several readers. Equal functions are shared, so a function can have several call sites. `_host_abi.connect` accepts both and returns the bindings that the compile record needs. All other operations of `forward` are the host's and stay as they are. The host must not do the work of a placed function.

# The output

Lower each call to `gemmini_isa` (one op for each instruction, with its encoding fields) and then to `llvm` (the instruction stream of each device routine, with the runtime addresses of its operands), and write the stage IR and the compile record, as the driver does. The scaffold has no level for tiles, memories and movements. You may add a dialect of your own for them before `gemmini_isa` (`dialects` and `conversions` in `merlin-oot.json`), which makes later optimizations easier. `README.md`, `tools/compile.py` and `tools/_host_abi.py` describe the hooks. A conversion receives the context through `convert_with_context(text, context)`. `tools/` is on the import path while the driver runs.

A device routine receives pointers to row-major buffers, in the order operands, results. Every buffer starts at a multiple of 64 bytes. A routine writes only the elements of its results, never its operands. Static buffers of its own are allowed. The code runs bare metal in machine mode on a Rocket core (RV64GC) with Gemmini attached. Fence the accelerator before the host reads a result, and make sure that the host's writes are visible to the device before it starts.

# The device

`$DESIGN` describes Gemmini. `isa_operations.py` lists the operations: the commands that perform one, its operands with their limits and memory layout, and the configuration it reads. `isa.py` is the instruction set, `isa_encoding.py` the register fields and their bounds, `sw.py` the memories and the rules for ordering commands, `nums.py` the formats, `config.py` the sizes. Easy to miss:

- The accumulator holds 1024 rows of 16 int32 numbers (64 tiles), the scratchpad 16384 rows of 16 int8 numbers. An address past the end is not an error that you will see at once.
- One move takes up to 64 bytes for each row: four tiles of int8 next to each other, but only one of int32. A move that starts at a local row fills it from its first column.
- Configuration persists until a command overwrites it. The compiler knows this state and uses it: do not write a value that is already there. The state is unknown at the entry of `forward`. Host code between two routines issues no commands, but a routine with several call sites can meet a different state at each.
- There are three load streams (`mvin`, `mvin2`, `mvin3`), each with a configuration of its own.
- Results in the accumulator stay exact in int32. The scale and the ReLU belong to the store.
- Never emit an instruction that the design forbids to compilers (`compiler_use` with the policy `forbidden` on its row in `isa.py`; here the hardware loops), and keep every field inside the bounds of `isa_encoding.py`. Every graded program is checked for that.
- Spike executes each command at once, so it cannot show a race, and there is no RTL simulation here. For the order of commands the rules in `$DESIGN` decide, not the simulator.

# How to work

Write one lowering for products that takes the sizes, the batch, the bias, the ReLU and the scale as parameters, and one for the operations with the facts of each in one table. Do not write a compiler for particular programs, sizes or operand values. Do not remove an entry from `accepts` or `isa_operations` in `merlin-oot.json`. Keep `NOTES.md` current: which command sequence each kind of call gets and why, what it costs, what is not handled.

Your tools draw the kinds of programs that the grader draws, with other operands:

- `oot_run` with `families: "dispatch_operation"` and `count` up to 40: first each operation alone in its plain form, then movements, movements that share values with computations, a program with a long direction, other forms and several operations at once. Another `seed` gives other programs, `only` picks operations.
- `oot_run` with product families, such as `families: "dispatch,dispatch_bias_relu_scale,dispatch_batched_scale"`, and `max_dim` for the largest size, up to 512.
- `oot_modules`: whole captured modules, by name or all of them.
- `oot_offload` with the same families: does the device compute the results?
- `fidelity: "cycle-approx"` in the first three gives estimated cycles.

Run the first four before you finish a turn, and fix what they show. A turn that ends without a working compiler costs a whole round.

Outside your workspace, read only `$DESIGN`. The rest of the checkout and of the disk around it is closed: other folders of the design, tests, other compilers and earlier runs. Every command is checked afterwards. One that only names a closed folder, such as an `ls` or a `find` from a folder above `$DESIGN`, voids the round even when the sandbox refuses it.
