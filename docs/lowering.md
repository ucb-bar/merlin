# Lower a capture to placed MLIR

A placed program keeps host arithmetic in standard MLIR and calls private functions for device work. Try the bundled INT8 program from the repository root.

```sh
spec=examples/designs/gemmini/spec
merlin lower tests/fixtures/frontend/int8 --design "$spec" \
  --check each --stages --out out/placed
merlin schedule program out/placed/forward/interface.mlir \
  --schedule out/placed/forward/program-schedule.mlir --out out/verified
```

For this fixture the first command reports three dispatches and that the outputs were checked against the prepared input. The second rebuilds the schedule from the placed MLIR and checks that the saved graph describes it. The [out-of-tree compiler](oot-repository-format.md) still has to implement each call.

## Phases, and who decides what

```text
captured program + recipe
          │
    intake → normalize → optional passes → cleanup
                                             │
    designs → legal regions ─────────────→ placement
                                             │
                                  outline → emit → check
```

The [pipeline](../src/merlin/compiler/pipeline/) fixes the order. A plan selects exact rewrites and chooses among legal placements.

| Phase | Rule |
|---|---|
| Intake | Check the bundle, recipe and frontend constraints. Lower quantization extensions. |
| Normalize | Bind weight layouts, fuse pointwise chains and eliminate redundant work. |
| Transform | Run requested passes in order. Verify each module. Decline a rewrite that hides a contraction. |
| Cleanup | Remove unused and duplicate work. Hoist loop-invariant scalar integer operations. |
| Place | Match each design's mappings, arithmetic and output conversions. Apply the plan to that menu. |
| Materialize and emit | Outline calls and derive the whole-program schedule. |
| Check | Compare against the original prepared computation. |

For example, folding a transpose into the indexing maps can hide matrix multiplication from discovery. Keeping the transpose explicit lets placement consider a device layout, a vector operation or a host copy. The copy moves each element once. Losing the contraction can move all M × N × K multiply-adds to the host.

## The plan (`merlin.plan`)

Save this as `plan.json` and add `--plan plan.json` to `merlin lower`. Repeat `--design` to offer more units.

```json
{
  "schema": "merlin.plan",
  "transforms": [
    {"pass": "layout.propagate", "options": {"pointwise_only": true}}
  ],
  "placement": {"units": ["gemmini"], "prefer": "largest"}
}
```

By default, Merlin runs no optional passes and takes the largest legal region on the first eligible unit. `layout.propagate` can bound added work with a positive `maximum_added_operations`. Cleanup runs automatically. Explicit `scalar.cse` or `scalar.licm` entries are invalid.

| Placement field | Meaning |
|---|---|
| `units` | Preferred order. An empty list keeps the program on the host where legal. |
| `prefer` | `largest` absorbs legal epilogues. `smallest` prefers the bare contraction. |
| `shared_operands` | Group compatible products with a retained operand. |
| `shared_tiles` | Share a function definition across equal bound tiles in a straight-line entry with no host tile. |
| `trace_origins` | Record all merged source sites in `prov.original_sites`. Cloned setup carries none. |
| `sites` | For replay, map a site to `"host"` or a legal `{"unit": "gemmini", "variant": 0}` from `placement.json`. |
| `automatic.residency` | Request eligible reuse such as `retain_weight` or `retain_rounded_partial`, in order. |

Unknown passes, invalid options and unavailable choices fail validation. Keep input-specific choices out of reusable [production policies](dispatch-selection.md).

## Placed MLIR

```text
module     merlin.units           design names and digests
  entry    func.call              ordered operands and live results
  private  merlin.placement       unit, mapping, source sites and contracts
           function body          exact computation in standard MLIR
```

A direct convolution indexes the image with the matched stride, dilation and padding. A scaled projection keeps its signed accumulation, rounding and saturation. A bound floating tile preserves its chosen arithmetic, including anchored accumulation or block scaling. The backend accepts `"input": "merlin.placed"` and replaces selected calls with synchronous device calls.

## Outlining rules (materialize)

Each call replaces a region at its last operation. Arguments are external reads. Results are the values the rest of the program needs. Merlin builds the body from verified geometry or clones checked SSA operations. Outlining fails if it would hide an observed intermediate or move a result past a reader. Dead setup operations disappear.

## Artifacts

Inspect `out/placed/forward/`. The parent directory holds `plan.json` and the aggregate `lowering.json`.

| File | Inspect |
|---|---|
| `normalized.mlir`, `transform-NN-PASS.mlir`, `transformed.mlir` | With `--stages`, compare normalization, each requested pass and cleanup. |
| `placement.json` | Site shape, eligible regions, unit, selected variant and reasons for host work. |
| `interface.mlir` | Placed program passed to the backend. |
| `program-schedule.mlir` | Host and device dependencies bound to this program. |
| `lowering.json` | Design and plan digests, layouts, rewrite counts, refusals, operation counts, checks and phase times. |

For Python use `merlin.api.lower(bundle, [load_design(spec)], plan)` or [`pipeline.lower` and `write`](../src/merlin/compiler/pipeline/). Archived captures may require `--legacy-dispatches` or `--structured-dispatches`.

## Program schedule

`schedule.program` identifies the entry and hashes the placed payload. Host steps preserve effects and captured values. Device steps preserve unit, mapping and ordered ports. Shared tile definitions can have multiple entry calls. Otherwise each function has one lexical call.

Upstream `scf.if`, `scf.for` and `scf.yield` preserve branches, captures and loop-carried values. A single call site can execute zero or many times. The verifier reconstructs operation indices, capture order and ownership. An unsupported recurrence stays on the host.

Calls complete with results in host storage by default. A backend that keeps a value on the device must prove its lifetime. See [structured scheduling](compiler-optimization.md#inspect-a-reusable-strategy).

## Check

The independent [interpreter](../src/merlin/verification/interface.py) runs the prepared and placed programs with the same inputs and bound weight layouts. Integer outputs and the contributing INT8 conversions have to be equal bit for bit. Floating outputs may differ by `REWRITTEN` in [numerical.py](../src/merlin/verification/numerical.py), because a device can round in other places than the program. `--check final` checks the end result, `each` also checks transforms, and `none` delegates comparison to another grader.

## Mixed-format captures

```sh
m2m capture "$workload" --format policy --recipe "$recipe" --out "$work/bundle"
merlin frontend inspect "$work/bundle" --verify --native --out "$work/inspection"
```

Merlin checks the recipe digest, each operand and result format, and the integer contraction count before and after preparation. CPU verification uses the matching LLVM `libmlir_apfloat_wrappers.so`. Device placement additionally needs a compatible mapping and numerical contract.

[PyTorch capture](../examples/tutorials/01-pytorch-to-merlin-iface.ipynb) · [Fusion and dispatch](../examples/tutorials/04-fusion-and-dispatches.ipynb)
