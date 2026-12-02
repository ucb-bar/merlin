# Device-resident application buffers (design, root track)

Status 2026-11-12: design only. Owner: root. Not yet implemented.

## Problem

Every compiled region in the native application uses the same fixed 64 MiB
DRAM I/O window at 0x90000000 (addresses are LUI/ADDI immediates in the Atlas
program). The generated C therefore does, per launch:

    io.write(window, host_input)  -> atlas launch -> io.read(window, host_output)

with source-f32 tensors in the host workspace and per-region f32<->bf16/fp8
conversion in C (`*_source_run`). For flow step 0 the census measured
~1.2 GB host I/O staging, 1,614 program loads and ~107 MB of FP8 weights
re-staged per invocation. On FireSim/U250 (shared DDR3) this host traffic and
the host conversions are system time that should not exist.

## Target

* One application-wide DRAM arena (declared 1.5 GiB) in the Atlas DMA domain.
* Every intermediate tensor between two Atlas regions lives in the arena in
  the producer's device representation (packed BF16 tiles, FP8 codes +
  exponent pages, i1 keep codes, f32 only where an op truly needs it).
* Weights are placed once at `bind_parameters` in device encoding and never
  re-staged.
* Host touches only the application inputs (prefix KV, action, timestep) and
  final outputs; between launches the host only (a) ensures the program image
  is loaded and (b) starts/polls.
* Host-side conversions disappear: representation mismatches between producer
  and consumer are resolved by on-device transitions (existing
  `device_boundary.py` packed-BF16 transitions) or by fusing the conversion
  into the producer/consumer region.

## Compiler pieces

1. **Representation propagation (application planner).** For each selected
   buffer choose a device representation from its producer region's native
   output; require each consumer to accept it or insert a device transition
   region. Record it in `selected-plan.json` (`placement: device_dram`).
   Host-memory representation only at application boundaries.
2. **Global arena allocation.** Liveness-based allocation of all device buffers
   (interval coloring over the topological launch order, tile-aligned),
   checked against arena + parameters + workspace + ELF disjointness; emits an
   address map artifact used by FireSim admission.
3. **Address binding of region programs.** Atlas DMA addresses are immediates.
   Two options:
   a. Specialize the final address assignment per call site at compile time
      (shared virtual pipeline, re-run only allocation/emission with the call
      site's buffer addresses; verifier proves footprint per call site).
   b. Emit a relocation table (instruction index, buffer id, hi/lo part) for
      explicit DMA address materializations only (existing
      `row_loop.virtual_program` relocates only explicit DMA addresses), and
      have the C loader patch a private copy before `atlas_host_load_raw`.
      Verifier proves the program is footprint-correct for *any* tile-aligned
      base satisfying the recorded constraints.
   Start with (a) for verification simplicity; measure binary count/size.
4. **Region C ABI.** Device-resident call path `{name}_run_resident(ctx,
   const uint64_t *input_addrs, const uint64_t *output_addrs)` without
   io.read/io.write; keep `_source_run` only for application boundaries.
5. **Weights.** `bind_parameters` places FP8 codes/exponent pages at their
   arena addresses once (device encoding, already-quantized payload).

## Verification

* Unit: allocation non-overlap/liveness tests; relocation/specialization
  footprint verifier tests; representation-propagation tests (match, device
  transition inserted, refusal when no device transition exists).
* Functional: flow step 0 v8 on npu_model functional backend with zero
  host<->device transfers between Atlas launches (only boundary I/O), outputs
  equal the v7 staged run bit-for-bit where representations are unchanged.
* FireSim: warm system window per MEASUREMENT_CONTRACT, transfer bytes and
  host cycles reported; compare to staged v7 baseline.

## Dependencies

* Compiler agent: transpose/layout propagation pass, constant mask folding
  (removes all 51 host regions and most pure-copy layout regions).
* Optimization agent: vectorized exact f32->bf16 / quantizer routes (removes
  scalar-core conversion loops; many disappear once intermediates stay BF16).
