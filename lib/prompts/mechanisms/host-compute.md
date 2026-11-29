---
id: mechanisms/host-compute
title: Host compute mechanisms
requires: []
any: []
facts: []
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/host_compute.md"]
---

# Host compute mechanisms

Applies when the host runs parts of the program: orchestration, address computation and regions the accelerator legally cannot execute. These mechanisms keep generated host code compact and correct.

Catalog facet `host_compute`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Host cycles inside the call window, split into orchestration and computation.
- Which host regions exist and the reason each cannot run on the accelerator.
- Generated host code size and compile time.

## Mechanisms

### Outline large generated host loops (`scalar_loop_outline`)

- **Does:** Extracts large generated host loops into separate functions.
- **Applies when:** The host compiler preserves accesses and operation order. Traits: no hardware trait (generic). Program prerequisite: large generated host functions.
- **Target supplies:** Nothing hardware-specific.
- **Evidence it worked:** Compile latency, code size and runtime cost.
- **Risks:** Call overhead and compile time can change; measure.

### Lower host tensor regions with compiler-generated host code (`owned_scalar_host`)

- **Does:** Generates host code for tensor regions that legally stay on the host.
- **Applies when:** The original operations are supported by the host profile. Traits: no hardware trait (generic). Program prerequisite: mixed graphs with regions the accelerator cannot run.
- **Target supplies:** Host profile and which regions the accelerator cannot execute, with the reason.
- **Evidence it worked:** Host operation coverage and host/accelerator seam costs.
- **Risks:** Host fallback for computation the accelerator supports is a compiler gap, not a hardware limit.

## Practical notes

- Keep supported tensor computation on the accelerator; justify each host region by a hardware or numerical exclusion.
- Generated host loops should be counted loops whose bounds come from the input shape, so code size does not grow with tensor size.
- Host work between device commands serializes with device execution unless the device can run ahead; move it before or after the device phase where legal.
- Measure host regions with the device phases, in the same call window, not in isolation.

## Correctness hazards

- Host fallback for computation the accelerator supports (a compiler gap, not a hardware limit).
- Outlining that changes evaluation order or aliasing.

## Anti-patterns

- Moving supported work to the host because a shape is large.
- Leaving host regions unjustified.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
