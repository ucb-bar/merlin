# Where the full graph runs

Merlin owns assembly, execution order, live state, and result readback. An OOT compiler returns compiled code and the bindings needed to call it. The workload supplies inputs and defines the application’s state updates. A target adapter implements individual device calls, including operand packing, instruction submission and synchronization. The shared implementation lives in [src/merlin/runtime](../src/merlin/runtime/).

The [runtime and execution notebook](../examples/tutorials/10-runtime-and-execution.ipynb) runs Python phase callbacks, checks a linked RV64 session against them, and replays one Gemmini ELF across local simulators.

## Returning compiled MLIR

A compiler that implements the native `merlin.c` ABI writes a `compile.json` containing the conversion passes, intermediate stages, and final LLVM-dialect MLIR. The generated OOT driver sets `"abi": "merlin.c"`. The last stage names the file that defines `forward`. Arguments are pointers to dense input arrays followed by pointers to caller-owned results in signature order. The device must finish writing the results before returning. The [OOT format](oot-repository-format.md) describes the stage and ABI checks.

Merlin validates the returned stages, translates LLVM-dialect MLIR, checks the entry signature, emits an object for the selected toolchain and links the executable. An OOT that emits a relocatable object or assembly can return its path in the same record. In that case the compiler is responsible for the binary calling convention. A device with its own instruction format supplies an adapter that binds its compiled image and ABI to an executable graph region. [Artifact handling](../src/merlin/runtime/artifact.py) · [Native linker](../src/merlin/runtime/toolchain.py)

For a self-checking RV64 ELF, `merlin runtime trace-grouped-elf ELF PLACED BUILD
--design DESIGN --sha256 DIGEST --out commands.json` rechecks the grouped compile
receipt and streams the first counter window around `forward` in `main` on pinned
functional Spike. The result records each grouped symbol, its native pointer
arguments, executed custom instruction words and register operands, and full
fences. Target verification compares these observations against the
source-bound command and storage plan. The trace adds no cycle estimate or
grading verdict.

For a conditional group, pass the invocation's exact inputs with
`--inputs ARGUMENTS.npz`, using the placed entry's argument order. The
reference interpreter determines the expected call sequence. The engine
monitors every declared grouped symbol, even when the expected sequence is
empty. Keep the input archive and ELF digest with the trace.

## Compiling scalar host code

`compile-host` accepts standard MLIR with scalar arguments and results. The
MLIR passes lower control flow, arithmetic, math, tensors, and buffers to LLVM.
An optional `--repo` selects the target options declared in `runtime/host.json`.
The example compiles a host entry and links it with an accelerator object for
the same target. The entry can call the accelerator object's exported symbols
using `func.call` and the platform calling convention.

```sh
merlin runtime compile-host host.mlir --entry main --out out/scratch/host
merlin runtime link out/scratch/host/host.o device.o --out out/scratch/program.elf
```

The compile directory contains the LLVM-dialect IR, lowering log, compile
receipt, and `host.o`. The linker adds the selected startup and runtime
libraries. The default RV64 runtime links Newlib math and supplies a bounded
heap and an HTIF output console. Use `run-elf` to replay an ELF that implements Merlin's self-checking
harness protocol. [Host compiler](../src/merlin/runtime/host_phase.py) · [MLIR pipeline](../src/merlin/infra/mlir.py)

The standard host compiler evaluates strict scalar FP32 exponentials in FP64
and rounds each result back to FP32. The same rule applies to host code in a
mixed program. It reduces platform differences before an INT8 rounding
boundary and keeps the surrounding arithmetic in FP32.
Casts between FP32, BF16, FP8 (`f8E4M3FN`, `f8E5M2`), FP6 (`f6E3M2FN`,
`f6E2M3FN`), FP4 (`f4E2M1FN`) and block scales (`f8E8M0FNU`) become integer and
FP32 operations that round once, to the nearest number and to even in the middle.
A number too large for the format becomes infinity in BF16 and `f8E5M2`, NaN in
`f8E4M3FN` and `f8E8M0FNU`, and the largest number in the FP6 and FP4 formats. A
block scale is a power of two, so the sign of a number is dropped and the middle of
two scales goes up, as in PyTorch. Tensors of FP6 and FP4 keep one number per byte, in
the lower bits. MLIR's own expansion is not used: it rounds to FP16 before FP8, and in
FP4 it rounds halfway cases up and drops the sign of small numbers.
[Host math lowering](../src/merlin/runtime/host_math.py)

A device tile takes its operands in a layout of its own: with the scales of the blocks
beside the codes, two FP4 codes in a byte, or indices into a codebook. `TiledProduct`
splits a product of FP32 matrices into the tiles of a design, converts the operands on
the host by the scale rule of the design's `app.py`, and converts the BF16 results back.
It consists of PyTorch operations, so a captured program contains the conversion.
[Operand layouts](../src/merlin/compiler/quantization/operands.py)

## Running a captured session

The entry point takes an OOT compiler repository, a model2MLIR bundle and a new output directory. The example below uses the checked-in three-phase int8 capture, a compatible Gemmini compiler and the simulator declared in the design. It requires the configured MLIR tools, RV64 bare-metal toolchain and simulator.

```sh
merlin runtime run-oot "$OOT" tests/fixtures/frontend/session-int8 \
  --design examples/designs/gemmini/spec --engine spike --repeat step=2 \
  --out out/scratch/runtime/session
```

The bundle defines three edges. The output of `encode` becomes the first input of `step`. The first `step` invocation reads its initial state and feeds its output back as the second invocation’s state. The final `step` output goes to `head`. The same interface accepts new inputs by phase name and runtime input ordinal. [Host/device assembly with a new seed](../examples/tutorials/08-host-device-ensamble.ipynb) · [Independent numerical test](../tests/integration/runtime/test_native_session_live.py)

Use `--element bf16` or another explicit extension type when an
`as_authored` bundle needs it. The frontend still checks operations and
shapes, and placement checks every admitted mapping against the design.

A bundle can initialize recurrent state from an earlier phase with a `bindings` edge, then update that state from its previous invocation with a `feedback_bindings` edge. Both use `from` with a program and result ordinal and `to` with a program and input ordinal. Feedback stays within one phase. Connected ports must agree in shape and dtype. With no earlier producer, the first invocation uses its captured input or explicit override. Existing same-phase entries in `bindings` still represent feedback.

For teacher forcing, save the prompt and decode tokens as NumPy `.npy` files. Input ordinals start at zero and count external input arguments in bundle order. The decode file's leading dimension is the repeat count. Each invocation reads its own tensor while the cache and position follow their feedback edges. The session receipt records the sequence digest.

```sh
merlin runtime run-oot "$OOT" "$BUNDLE" --engine spike --out "$RUN" \
    --input "prefill:0=$PROMPT_NPY" --repeat decode=32 \
    --input-sequence "decode:0=$DECODE_NPY"
```

The same options work with `run-host`. In Python, pass `inputs={('prefill', 0): prompt}` and `input_sequences={('decode', 0): tokens}` to `run_host_session` or `run_oot_session`. An external input without an override or sequence uses its captured value.

Use `--rotate-feedback` or `rotate_feedback=True` to alternate two separate,
aligned buffers for a recurrent result and its matching input. The first
invocation still reads the existing initial value. Later consumers and final
readback use the buffer holding the last result. Shared feedback results keep
separate copy buffers for each recurrent input. The receipt records the
selected phase ports and eliminated copies. Copying remains the default.

For phases compiled separately, pass ordered `CompiledPhase` entries to
`merlin.runtime.native_session.link_compiled_session`. Each entry names a phase
from the bundle and supplies its bare-pointer `forward` object or assembly, ABI
parameters, and any physical input layouts. The linker checks the declared ABI
against the bundle and constructs the same recurrent harness used by
`run_oot_session`. The caller supplies verified artifacts and checks the
resulting executable against its numerical reference. [Compiled-phase test](../tests/integration/runtime/test_native_session_live.py)

`merlin runtime run-host BUNDLE --design SPEC --engine spike --out DIR` compiles every phase for the RV64 CPU with upstream MLIR. The host-only bare-metal path promotes small static buffers to the stack and requires the remaining program to link against the configured runtime. The design selects the execution engine.

`merlin runtime run-elf ELF --target gemmini --engine spike --engine verilator --sha256 DIGEST --out DIR` replays a self-checking harness on each selected pinned engine. It records the shared ELF digest, engine build identities, correctness, and cycles for timed engines in `elf-replay.json`. The executable must report its result using Merlin's harness protocol. [Runtime notebook](../examples/tutorials/10-runtime-and-execution.ipynb)

For an interface-input compiler Merlin uses the selected dispatch forms. For a prepared-input compiler with a design, Merlin asks discovery whether it recognizes a direct, rewrite or conditional device candidate in the phase. It sends a candidate-bearing phase to the OOT and compiles a phase with no recognized candidates on the control CPU. The Gemmini example compiles two projections through the OOT and the final strided slice through upstream MLIR. A bare-metal host phase must be supported by the installed lowering passes and its linked runtime services. [Placement](../src/merlin/runtime/host_phase.py)

Both session commands write `assembly.json` after linking. It gives relative paths and SHA-256 digests for each phase's exact native MLIR input, its schedule and lowering proofs when available, the chosen link input and its renamed object. It records the checked bare-pointer parameters, input layouts, first-invocation and recurrent producers, repeat counts, harness, argument image, and ELF. `session.json` links to this receipt. Readback returns the last invocation of the last phase. Annotated Spike's timing and command counts cover the whole session and every repeated invocation inside its counter window. [Assembly and execution](../src/merlin/runtime/native.py)

A compiler repository may supply `runtime/host.json` for the native session.
Its `target_triple`, `compatible_triples` and `object_flags` apply to LLVM
emission for both host and OOT phases. `expand_bf16` enables the MLIR cast
expansion for host phases. Casts from FP32 to BF16 do not need it.
Set `optimize_host_ir` to opt into upstream LLVM's
`default<O2>` pipeline before host object generation. It preserves the selected
target and IR arithmetic flags. `contraction_lanes` selects scalar output blocking
for host contractions with an explicit ordered FMA loop, a contiguous output axis,
and a shared input load. Each output keeps its own accumulator and reduction order.
The default is `1`. Supported widths range from `1` to `8`. [Contraction legality](../lib/transformations/global-opt/host_contraction.py)

Set `reuse_host_temporaries` to `true` to reuse aligned space in the bufferized host graph's scratch arena. Merlin follows the aliases of each static allocation through casts, subviews and reshapes. Two buffers can share bytes when their entire chains have disjoint lifetimes. Buffers passed to external calls or used through nested or opaque operations keep separate storage. The compile receipt records the selected scratch size. The default preserves the original allocation policy.

The optional `toolchain` selects the assembler and
link driver (`cc`), the symbol tool (`objcopy`), and their bin directory
(`bin_dir`). Both tools must be executable. The toolchain paths are relative
to the compiler repository by default. `checkout_env` can name a configuration
variable that points to a different checkout. `cflags` supplies ordered driver
tokens for native compilation and linking. `includes`, `startup` and
`linker_script` are relative to the declared `runtime_root`. `startup` lists sources or objects
in link order. With a toolchain declaration, the repository also supplies a
`cycle_reader` defining `static unsigned long cycle(void)`, and ordered
`link_inputs` and `device_link_inputs` for sessions with host phases and
device-only sessions, respectively. Strings are passed verbatim to the linker,
one token per string. Use `{"file": "helper.c"}` for a profile-relative source or
object. The default RV64 toolchain supplies the common host libraries whenever
Merlin compiles a host phase, including fallback in a backend-owned session.
An explicit `link_inputs` list supplies the profile's host libraries.

The generated `session.elf` contains the phase implementations, initial arguments, state buffers, and ordered calls. `phase-*/` holds the compiler inputs and returned code. `session.json` records placements, bindings, repeat counts, engine identity and ELF digest. `outputs.npz` contains the tensors read from the final invocation. Timing claims depend on the selected engine’s fidelity. Annotated Spike measures the complete ordered session inside one digest-bound entry, including repeated phases and recurrent state copies. Reports expose whole-session estimated cycles and observed target command classes. They do not assign time or commands to individual phases. Compare session outputs independently of the timing receipt.

When Merlin compiles the host graph of a compiler with outlined dispatches, the conversion of tile operands to the device format runs before the counted session if it depends only on stored tensors or on the inputs of the program. Merlin compiles these conversions into two functions, one for weights and one for inputs, and the phase takes their results as extra arguments. `cycles` in `session.json` covers the model alone. `preparation_cycles` gives the cycles for each of the two kinds, once per session. A value that a dispatch or another operation of the model computes is converted inside the model and stays in its count. So does an input that another phase, an earlier invocation or an input sequence supplies. [Preparation](../src/merlin/runtime/pre_model.py)

The built-in RV64 toolchain shares byte-identical read-only parameters after layout conversion. For large images, `--argument-layout auto` moves immutable arguments to a separate read-only segment and references them through a nearby 64-bit pointer table. Select `near` or `far` to reproduce either layout explicitly. Use an engine whose declared memory range contains the linked segments. A custom native toolchain uses its provider's layout. [RV64 session linker supplement](../src/merlin/runtime/rv64_session.ld)

## Running mixed host/device regions

An interface-input OOT can hand a standard MLIR host graph to Merlin. The
graph preserves the original function signature and names synchronous device
routines. Merlin compiles its control flow and tensor operations, allocates
fixed temporaries, and combines the host object with the device object. The
host pipeline folds layout changes into elementwise consumers and fuses
elementwise operations where MLIR can preserve their indexing and scalar arithmetic. The
session linker then links the resulting phase with the harness and platform
runtime. [Host graph compilation](../src/merlin/runtime/host_calls.py) · [OOT format](oot-repository-format.md)

For a backend with native image and host bindings, `assemble_regions` takes ordered operations with SSA reads and writes. It groups consecutive host operations and keeps device calls and explicit intrinsic boundaries in order. `link_regions` checks graph inputs, definitions and returns before binding any call. During execution, each result becomes the next consumer’s input and its slot is released after the final reader. `link_calls` applies the same execution contract across phases and application state updates. [Graph executor](../src/merlin/runtime/graph.py) · [Region and state tests](../tests/unit/runtime/test_graph.py)

Atlas uses this interface for the mixed regions of each phase, and for the prefill/decode cache and denoising loop across phases. The Atlas OOT binds compiled host functions and synchronized NPU image invocations. The Atlas experiment uses its functional instruction model. This execution mode does not require a single RV64 ELF for the Atlas graph. [Atlas design and runtime examples](../examples/designs/atlas/README.md)

### Calling an OOT device image from MLIR

`emit_image_call` checks that an OOT compile receipt belongs to the original placed MLIR and selected spec. It writes a typed `func.call` whose declaration names the `.bin` and compile receipt using paths relative to the MLIR file. The declaration pins the receipt by SHA-256. The receipt pins the image and ABI hashes, the spec, and the ISA encoding. Keep the MLIR and compile directory together when moving the artifacts.

Use `link_runtime_calls` to attach one or more compiled images to existing
external declarations in a typed MLIR graph. Each binding identifies the
placed source and compile receipt. Merlin checks the source identity and
requires the declaration and compiled entry to have exactly the same
argument and result types. Host declarations can be bound when the graph
is loaded.

`image_binder` reads `runtime/device-image.json` from the OOT repository. Its `adapter` is a repo-relative Python file defining `bind_image(image, signature, *, design, **options)`. The adapter checks the typed signature against the generated buffer layout and returns a synchronous call accepting live argument bytes and a runtime context.

`link_image_calls` accepts a straight-line MLIR graph of calls to external
declarations. Device declarations carry the image and receipt attributes.
With an explicit `bind_host(symbol, signature)` callback, ordinary declarations
can bind compiled host functions. The callback returns a synchronous callable
with ordered inputs and results. The graph transfers the live device result
to the host after completion. Use `compile_host` for standalone host regions
and the mixed-region API to assemble larger graphs.

A platform integration can explicitly pass a qualified `AsyncQueue` to
`image_binder`. An adapter that implements `bind_image_async` can return an
`AsyncRegion` for a supported image. The default binding remains synchronous.
Queue depth limits independent submissions. With device forwarding enabled,
the platform qualifies whole-dispatch device visibility and stable host results.
The adapter reserves every output before issue. Merlin checks the reservations
against outstanding device readers and host values using half-open physical
ranges supplied by the adapter. Device consumers receive the buffer handle and
its producer event. All ports share the dispatch event. Each buffer keeps its
own lifetime through its last queued reader. Merlin drains at a host boundary
and waits for host-visible values at the graph return.
An adapter can supply `wait_selected(event, ports, context)` to skip copying
results whose graph values have no remaining host use. It still completes all
effects of the submission, including when the requested port list is empty.
If a launch or wait fails, the queue retains outstanding buffers until its
platform callback establishes quiescence. The caller can invoke `queue.recover()`
to retry that confirmation.

The queue qualification is supplied by the execution platform. It records
the platform identity, the qualification evidence digest and which adapter
features the graph may use. Atlas's Arc and Penguin adapters currently provide
synchronous completion. Its bare-metal C runtime separately exposes start,
poll and wait, with a single active launch per host and a host visibility check
before giving up buffer ownership. Python image binding continues to use
synchronous completion on those platforms.

The Atlas example compares the binary's register geometry, formats and buffer sizes with its selected spec and native encoder. The OOT adapter runs the binary through CIRCT Arc and reads back BF16 tensors. The notebook swaps two live inputs and checks that the outputs swap. [Atlas binary execution](../examples/tutorials/02b-dispatch-and-native-validation.ipynb#link-the-binary-to-a-typed-mlir-call)

The [host/device assembly notebook](../examples/tutorials/08-host-device-ensamble.ipynb) emits
a C11 session with typed prefill and decode entries and a checked C cache
update. Merlin derives the workspace and reuses released values. The example
executes two inputs and checks live cache propagation and error handling.
