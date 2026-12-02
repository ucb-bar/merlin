# Device-resident buffers: implementation plan (Plan agent, 2026-11-12)

I've finished the design (read-only, no files touched), and it takes your three new facts into account:
- **Compiler fold pass:** I assume it removes most `exact_float_device` regions and pure-copy layouts.
- **4 GiB coherent DRAM:** this changes the memory map in §4, and cache maintenance is no longer needed.
- **Merge a67b14143:** line numbers below are from the current HEAD.

## 1. Where representation, placement and addresses are decided today

- **Representation:** `application.py` `AtlasApplicationAdapter.plan`, `ports()` at L1244-1254, hard-codes `ValueRepresentation("host_memory","dense",<source dtype>)` for every port. `semantic_regions.py` `outline_semantic_regions` rejects transitions (L291) and any dtype change (L306). `global_plan.py` `verify_global_plan` (L325) never checks that a producer's output representation matches its consumer's input.
- **Host arena:** `semantic_application._render` L86-97 builds `ArenaRequirements(capacity, 2i, 2i+1)` → `runtime/program.py build_program` (L126) → `arena_plan.plan_bounded_arena` (L467). Sizes come from `_buf_bytes(shape, source dtype)`; the `physical_sizes`/`reserved`/`persistent` options exist but are unused. `dispatch_c.emit_program_c` `pointer()` (L217-220) turns offsets into host pointers. Peak today is 9.26 MB of f32.
- **Device addresses:** `binding.py` L231-251 defines `DRAM_BASE`/`dram_slots` (a 64 MiB window, 32-bit only). Each region allocates its own slots from slot 0:
  - `plan_boundary_abi` L2827-2888, plus `pointwise.plan_abi`, `reduction.plan_abi`, `resident_graph.plan_abi`;
  - `row_loop.prepare_plan` L120-145;
  - the layout_device, exact_float and quantizer plans.

  They are passed as `fixed_inputs`/`fixed_outputs` in `compile_region` (L1645-1726). So every region starts at `0x90000000` and re-stages its data. `selection_materialization.bind_pointwise` (L131-200) re-derives addresses and requires the virtual program to be byte-equal to the canonical one (L193).
- **Host conversion and staging** happen in the generated `_source_run`. In region_195 that means RNE encode, a clamp, a check against admitted code ranges (returning `INPUT_DOMAIN` on failure), packing and broadcasting into pair-half tiles, an `io.write` per 2 KiB, then readback, reassembly and widening. `application_c_context.application_binding` gives all regions one shared `device_scratch`. Weights are repacked on every launch (region_194 packs its 23 KB FP8 `arg795` each call).

## 2. Representation propagation

Three physical layout families appear in the compiled package:
- **T:** `mn_tiles_bf16_pair_halves` / `row_column_zero_bf16_pair_tiles`, i.e. 32×32 BF16 tiles at byte offset `(c/16)*1024+(r*16+c%16)*2`. Used by pointwise, the `already_quantized` output, reduction and softmax.
- **D:** dense chunked bytes. Used by `exact_float_device`, `activation_quantize_device` and `layout_device`.
- **Q:** FP8 32×32 byte tiles plus 2 KiB exponent pages. Used by `already_quantized` inputs.

Extend `ValueRepresentation` with `placement="device_dram"`, layout T/D/Q, and attributes for the tile grid, `tail` (zero or undefined), `neg_zero` and the proven code-range domain. Then add `verify_representation_flow`: each producer→consumer edge must have equal representations or an explicit `TransitionAlternative`, lowered via `device_boundary.virtual_transition`.

Is passing producer BF16 directly bit-exact? Re-encoding an exact BF16 widened to f32 with RNE gives back the same code, so yes in principle. But each consumer's admission check must still run on device. A failed check writes a per-boundary status word to a status page instead of returning `INPUT_DOMAIN`.

| Consumer | Producer format | Bit-exact? | Needed |
|---|---|---|---|
| pointwise / pointwise_math | T bf16 | Yes, with guard | `device_boundary` identity with admitted ranges and non-finite rejection. Tails don't matter (elementwise). Row broadcast (bias 720→50×720) needs a new `broadcast_row` kind; for parameters, pre-expand at bind instead. |
| reduction | T | Yes, with guard | Canonicalize -0 (the encode does `code==0x8000→0`) and pad tails with zero. Pointwise outputs have nonzero tails (e.g. exp(0)=1), so the boundary must re-pad. |
| select_keep_masked_softmax (16) | T + i1 | **No** | Host admission includes mask pairing (0x3f80 with 0xc200), "at least one kept per row" and a per-row max−min span check. These are data-dependent row reductions that `device_boundary` can't express. Keep this boundary staged until the softmax program emits these checks as status. |
| already_quantized | D fp8 codes + i32 exponent | Byte relayout only | D→Q relayout. The FP8 code-set check (0, 8..126, 136..254) needs a device check or a proof from the quantizer's output domain. Weights pre-packed as Q at bind. Output is BF16 T (the "f32" is only host widening), so it passes straight to pointwise. |
| exact_float_device (f32→bf16) | bf16-exact | Identity | The fold pass removes most. Residual ones become an identity boundary with a non-finite check. On a genuine f32 application input it stays a real device conversion; the host only writes raw f32. |
| activation_quantize_device | D bf16 | Yes | T→D relayout (32-byte DMA runs) that excludes tails. |
| layout_device (771) | any | Yes (raw bytes) | Derive element size from the representation, not the source dtype. Initially D in and D out with T↔D boundaries around it; the fold pass should remove most. |

On failure behaviour: the staged run stops at the first failing region, while the resident run finishes and then refuses to publish outputs. The published outcome is the same; the status page records which boundary failed first.

## 3. Address specialization — recommend (a), per call site

- **Verification:** the native checks (`--verify-atlas-machine-stream`, `--verify-atlas-timing`, `atlas.input/output_dram_base/bytes`) and the existing bind paths already work on concrete addresses. Option (b) would need two new pieces:
  - a pass guaranteeing each buffer base is a single unfolded LUI/ADDI pair (today constants fold, row_loop adds offsets, and `binding.py` uses `address-(1<<32)` sign tricks);
  - a verifier that proves footprints for any base address.
- **Runtime cost is the same either way.** `atlas_host_ensure_loaded` compares the whole image, so a relocated copy reloads exactly as often as a specialized binary. Images are 72-364 words, nowhere near the 64 KiB IMEM limit.
- **Program count control:** make allocation period-aware. Use `region_loop.analyze_region_loop`'s offset/period to give corresponding buffers in every loop trip the same arena offsets, with carried values alternating between two slots. Target ≤2.5× the current 118 distinct images.
- **Caches:** keep addresses out of `materialization_identity`, so the canonical body is cached as today. Add a second-level cache keyed by (materialized digest, address tuple) for the cheap re-emission step (`virtual_program` → atlas-opt → emit). `export_region` gains an `addresses` argument that verification derives from the replayed device plan.
- Fall back to (b) only if the number of distinct binaries or compile time exceeds budget.

## 4. Global arena

- **Ordering change:** device placement must happen before `compile_region`. Sequence: `application_plan` → outline → new adapter hook `device_footprints(region, alt)` (tile-padded bytes per port) → `plan_bounded_arena` → compile regions with addresses.
  - `plan_bounded_arena` gets `alignment=2048` (`device_boundary` requires it), `persistent` = params and application I/O, `reserved` = status page plus one shared private-scratch frame (launches are serialized).
  - Lifetimes use the existing synchronous 2i/2i+1 events.
- **Memory map:** today's DMA ABI only reaches 32-bit addresses, so device buffers must sit in `0x90000000`–`0xFFFFFFFF` (1.75 GiB). The host ELF, heap and stack go below `0x90000000`, which needs checking against the linker script.
  - **Capacity:** the 738 MB `parameters.bin` is the source payload, not device-encoded weights (FP8 is about 107 MB), and intermediates should be roughly 5-10 MB of BF16 with tiles. The declared 1.5 GiB arena is far larger than needed, so compute the real size.
  - **Upper range:** `0x100000000`–`0x17FFFFFFF` is usable only once DMA high-half support is proven.
- **Artifact:** emit `device-memory-map.json` for FireSim admission (disjoint from the ELF).

## 5. C ABI

- **Region:** add `{name}_launch_resident(ctx)` = `ensure_loaded` + `start` with the compile-time buffer list + `wait`, with no io calls. Keep `_source_run` only for regions at the application boundary.
- **Driver:** `DispatchCall` gains `device_resident`. `emit_program_c` stops emitting pointers for device buffers. Boundary upload/download calls write application inputs into the arena and read outputs back. Memory is coherent, so set `coherent=1` and drop cache sync.
- **Application:**
  - `{name}_bind_parameters` copies a compiler-produced `parameters.device.bin` (Q tiles, exponent pages, pre-broadcast biases, checked by SHA) into its range once.
  - `{name}_run` reads the status page and refuses to publish outputs if any word is nonzero.

## 6. Commit sequence (each with tests and a gate)

0. **Fixtures and counters.** Small graphs: pointwise→pointwise→reduction, quantize→already_quantized→pointwise. Gate: baseline transfer bytes, launches and image loads.
1. **Representation vocabulary and flow checker**, still `host_memory`. Gate: flow-v7 recompiles byte-identical except `selected-plan.json`; a mismatched edge is refused.
2. **Per-kind proof harness.** Enumerate all 65,536 BF16 codes against each encode policy (pointwise, silu, reduction -0, exact_float) to show `encode(widen(b))==b` on the admitted set. Gate: a published exact / needs-guard / fails table.
3. **Raw BF16 tile pass-through for T→T edges, still through the I/O window.** The host checks admission on raw codes and does no widening. Gate: output SHAs equal v7.
4. **Device plan plus specialized addresses for one MLP subgraph**, with `device_boundary` guards and the status page. Gate: npu_model, bit-identical outputs, zero host↔device transfers inside the subgraph.
5. **Device-encoded weights placed at bind.** Gate: host-to-device bytes per step drop by about the weight volume.
6. **All T kinds, reduction, T↔D relayouts; period-aware allocation; second-level cache.** Gate: ≤300 distinct images; compile time reported; host-to-device bytes = application inputs plus softmax only.
7. **Softmax on-device guard.** Gate: zero transfers between launches; equal to v7 bit-for-bit.
8. **FireSim admission and a warm measurement** under MEASUREMENT_CONTRACT.

## 7. Risks

- Softmax row-span and mask checks have no device equivalent yet.
- Tail contents and broadcast handling are easy to get silently wrong for reductions and contractions.
- Per-call-site compile time.
- Unproven DMA high-half (32-bit ABI limit).
- The verifier must replay the device plan before export.
- Errors surface late in the resident run.
- The ELF must not overlap the device range.
- Leftover host regions become new application boundaries.

### Critical Files for Implementation
- /scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/merlin/src/merlin/compile/semantic_application.py
- /scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/merlin/src/merlin/compile/semantic_regions.py
- /scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/merlin/src/merlin/xdsl_dialects/lowering/arena_plan.py
- /scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/atlas-mlir/python/atlas_mlir_native/application.py
- /scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/atlas-mlir/python/atlas_mlir_native/binding.py (plus `device_boundary.py`, `selection_materialization.py`, `application_c_context.py`)