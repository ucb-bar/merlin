# Running a compiled graph

Merlin links the phases of a model2MLIR capture, carries state between calls and
reads back the last result. The out-of-tree (OOT) compiler supplies the compiled
code and its calling convention. A platform binding submits device work and
reports completion.

| Goal | `merlin runtime` command | Evidence |
|---|---|---|
| Compile a standard MLIR entry | `compile-host`, then `link` | Lowered IR, object and linked executable |
| Establish an RV64 CPU baseline | `run-host` | One host implementation per phase |
| Run a mixed session | `run-oot` | Phase placement, linked program, results |
| Compare simulators | `run-elf` | One ELF digest, separate engine reports |
| Inspect a grouped call | `trace-grouped-elf` | Ordered commands and ABI arguments |
| Load a flat RV64 program | `run-flat` | Functional replay with a load map |

[Runtime notebook](../examples/tutorials/10-runtime-and-execution.ipynb) ·
[CLI options](../src/merlin/runtime/cli.py) · [Engine declarations](../examples/designs/gemmini/sims/)

## Running a captured session

Use the [INT8 fixture](../tests/fixtures/frontend/session-int8/bundle.json),
a compatible Gemmini compiler in `$OOT`, MLIR tools, the RV64 bare-metal
toolchain and the configured simulator.

```sh
merlin runtime run-oot "$OOT" tests/fixtures/frontend/session-int8 \
  --design examples/designs/gemmini/spec --engine spike-timing \
  --repeat step=2 --out out/scratch/runtime/session
```

```text
encode ───────────┬───────────────┐
                  ▼               ▼
initial state ──► step 0 ───────► step 1 ──► head ──► outputs.npz
                         state
```

Both calls read the same encoded tensor. The second call reads the first
call's result as its state. Connected ports must agree in shape and dtype.
Use `bindings` for initial values and `feedback_bindings` for repeated updates
within a phase. The first invocation uses its captured value or override
unless another phase initializes it.

Inspect these files in order.

1. `phase-*/` contains each compiler input and its returned code.
2. `assembly.json` binds the phase inputs, schedules, link objects, argument
   layouts, producers, harness and ELF by path and digest.
3. `session.json` records the engine, placements, bindings and repeat counts.
   Compare `outputs.npz` independently with reference outputs. Annotated Spike
   estimates cycles for the entire counter window, including repeats and state
   copies. A session total cannot assign costs to individual phases.

[Session assembly](../src/merlin/runtime/native.py) ·
[Independent numerical test](../tests/integration/runtime/test_native_session_live.py)

<details>
<summary>Teacher forcing and state buffers</summary>

For a bundle with prefill and decode phases, supply NumPy arrays by phase and
zero-based external input ordinal. The decode array's first dimension must
match the repeat count. Merlin records its digest.

```sh
merlin runtime run-oot "$OOT" "$BUNDLE" --engine spike-timing --out "$RUN" \
  --input "prefill:0=$PROMPT_NPY" --repeat decode=32 \
  --input-sequence "decode:0=$DECODE_NPY"
```

The same input options work with `run-host`. In Python, pass
`inputs={('prefill', 0): prompt}` and `input_sequences={('decode', 0): tokens}`
to `run_host_session` or `run_oot_session`. For `as_authored` bundles, declare
required extensions with options such as `--element bf16`.

By default Merlin copies recurrent state. `--rotate-feedback` alternates two
aligned, disjoint buffers on eligible edges. The last writer supplies final
readback. Shared feedback results keep separate copies. Inspect the receipt
for eliminated copies.

With the built-in RV64 toolchain, `--argument-layout auto` shares identical
read-only parameters and moves large images behind a nearby pointer table.
Use `near` or `far` to reproduce a layout. Check the simulator's address range
against the [linked segments](../src/merlin/runtime/rv64_session.ld).

</details>

## Returning compiled MLIR

For `merlin.c`, the OOT compiler returns `compile.json` with conversion stages
and a final LLVM-dialect entry. Merlin checks the signature and links it.
A compiler returning an object or assembly must implement the ABI itself.

```text
forward(input pointers in argument order, caller-owned output pointers in result order)
```

Arrays are dense. The device must finish writing results before return.
For separately compiled phases, pass ordered `CompiledPhase` records to
[link_compiled_session](../src/merlin/runtime/native_session.py). The linker
checks each phase ABI and physical input layout against the bundle.

<details>
<summary>Static drivers and aliasing</summary>

Large host regions can take a pointer list with `merlin.c.list`. The OOT entry
still uses `merlin.c`. The [static driver](../src/merlin/runtime/static.py)
requires workspace below 4 GiB when writing pointer tables.

By default the driver copies results after all fallible calls. This permits a
state and its update to share a buffer. An output must avoid the workspace and
inputs needed by later copies. With `results_in_place`, eligible terminal host
writes skip the copy. The driver returns `-1` on overlap with the workspace or
a live input. The caller must keep outputs mutually disjoint.

</details>

## Compiling scalar host code

A standard MLIR function can invoke a device symbol with `func.call`. Compile
both objects for the same platform and calling convention.

```sh
merlin runtime compile-host host.mlir --entry main --out out/scratch/host
merlin runtime link out/scratch/host/host.o device.o --out out/scratch/program.elf
```

The host compiler lowers control flow, arithmetic, math, tensors and buffers.
Strict FP32 exponentials use FP64 internally and round back to FP32 before
subsequent operations. [Host math](../src/merlin/runtime/host_math.py) ·
[Lowering passes](../src/merlin/infra/mlir.py)

<details>
<summary>Host code generation and linker options</summary>

Use `--repo "$OOT"` to load [runtime/host.json](../src/merlin/runtime/host_phase.py).
The design's `sw.py` can declare the control CPU extensions used by the scaffold.

| Option | Effect |
|---|---|
| `target_triple`, `compatible_triples`, `object_flags` | Select compatible host and OOT objects. |
| `expand_bf16` | Expand casts. Without it, the built-in runtime supplies the bf16 conversions. Values used only for transport may move as 16-bit integers. |
| `optimize_host_ir` | Run LLVM `default<O2>` before object generation. Enabled by default. |
| `contraction_lanes` | Block 1–8 contiguous outputs with independent ordered accumulators. Default 1. |
| `data_cache` | Supply `bytes` and `line_bytes` to tile eligible static permutations. |
| `reuse_host_temporaries` | Share scratch storage between disjoint lifetimes. Opaque uses keep separate buffers. |
| `join_in_place` | Write supported static slices into final destinations. |

A custom `toolchain` supplies `cc`, `objcopy`, `bin_dir`, ordered `cflags`,
`runtime_root`, includes, startup objects and a linker script. Paths default
to the repository. `checkout_env` can select a different checkout. Supply a
`cycle_reader` defining `static unsigned long cycle(void)` and ordered
`link_inputs` and `device_link_inputs` for host and device libraries. Give
each linker token as a string and each relative file as `{"file":"helper.c"}`.
The built-in RV64 runtime supplies Newlib math, a bounded heap and HTIF output.

[Linker](../src/merlin/runtime/toolchain.py) ·
[Contractions](../lib/transformations/global-opt/host_contraction.py) ·
[Permutations](../lib/transformations/global-opt/host_permute.py) ·
[Slices](../lib/transformations/global-opt/host_slices.py)

</details>

## Running mixed host/device regions

For a prepared input, discovery identifies candidate phases for the OOT.
The CPU compiles phases with no recognized candidate. An interface-input
compiler instead uses the selected dispatch forms.

A [native host graph](../src/merlin/runtime/host_calls.py) retains the original
signature and calls synchronous device routines. Alternatively,
[assemble_regions and link_regions](../src/merlin/runtime/graph.py) group
consecutive host operations, preserve device boundaries, check SSA definitions
and release each slot after its last reader. `link_calls` extends the same
contract across phases.

### Calling an OOT device image from MLIR

```text
placed calls ──► image slices ──► OOT compiler ──► program.bin + ABI
     │                                                    │
     └──────────► typed graph ◄──── checked bindings ──────┘
                        │
                        ▼
               host spans + device calls
```

1. `PlacedProgram.image_graph(selection)` groups adjacent calls on one unit.
   Each external SSA value becomes one port in first-use order. The backend
   must admit the physical footprint. `adjacent_images()` selects maximal
   adjacent calls for a fixed comparison. To measure a launch boundary with
   the same dispatches, pass `split_before=[1]` to start another image at
   dispatch 1 (zero-based). For a paired benchmark, pin the same cut with
   `image_panel.create_panel(..., programs=True, split_before={"forward": [1]})`.
   Host operations and changes of unit always break a run. The panel reports
   device cycles only. `native_images(selection)` gives
   `compile_host_graph` the same image ports while keeping scalar values
   inside the host function. `bind_group` separately requires connectivity.
2. `emit_image_call` checks source and design identities and writes a typed
   `func.call` with relative paths to the binary and pinned compile receipt.
   Keep the MLIR and compile directory together.
3. `link_runtime_calls` checks each declaration's signature. Run
   `verify_image_graph` as well. Two images with identical signatures could
   otherwise trade places.
4. `link_image_calls` binds external image and host functions.
   Use `image_binder` only with a trusted OOT runtime. Its
   `runtime/device-image.json` names executable adapter code.

[Image binding](../src/merlin/runtime/device_image.py) ·
[Swapped-image tests](../tests/unit/oot/test_image_graph.py) ·
[Host and device example](../examples/tutorials/08-host-device-ensamble.ipynb)

<details>
<summary>Asynchronous completion</summary>

Synchronous return is the default. A platform must qualify an `AsyncQueue`
and implement `bind_image_async` before it can submit independent images
concurrently. An output reservation cannot overlap outstanding readers or
live host values. All results share one completion event but keep separate
lifetimes through their final readers.

The queue drains at host boundaries and waits for host-visible results at
return. `wait_selected` may skip unused result copies but must complete every
effect. After a failed submission or wait, the queue retains buffers until
the platform confirms quiescence. Use `queue.recover()` to retry.
[Graph tests](../tests/unit/runtime/test_graph.py)

</details>

## Replay one binary

Use an ELF implementing Merlin's self-checking harness protocol. Supply
the trusted digest from its build record. An arbitrary linked program
may lack that harness.

```sh
merlin runtime run-elf "$ELF" --target gemmini --engine spike-timing \
  --engine gsim --sha256 "$DIGEST" --out "$RUN/replay"
```

`elf-replay.json` records build identities, correctness and timed engines'
cycles. For a grouped call, use `trace-grouped-elf ELF PLACED BUILD --design SPEC
--sha256 DIGEST --out commands.json`. Pass `--inputs ARGUMENTS.npz` for
conditional execution. The trace records pointers, words, operands and fences
inside the first counter window. It supplies no timing verdict.
