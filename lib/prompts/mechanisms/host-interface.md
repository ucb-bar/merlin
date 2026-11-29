---
id: mechanisms/host-interface
title: Host interface mechanisms
requires: []
any: ["rocc", "mmio_csr"]
facts: ["Design.software.address_spaces", "Design.software.programming.ingress"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/host_interface.md"]
---

# Host interface mechanisms

Applies when tensors cross the host/accelerator call boundary through descriptors or pointer arguments. The ABI must transport exactly what the callee expects, without hidden copies.

Catalog facet `host_interface`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Descriptor construction cost per call.
- Copies introduced at the boundary and their bytes.
- Pointer validity and buffer lifetimes across the call.

## Mechanisms

### Pass ranked tensor descriptors exactly across the call boundary (`descriptor_transport`)

- **Does:** Constructs the exact descriptor layout (base, offset, sizes, strides) the callee expects, without implied copies.
- **Applies when:** Descriptor layouts and buffer ownership are observed, not assumed. Traits: any of `rocc`, `mmio_csr`. Program prerequisite: ranked tensors crossing the host/device ABI.
- **Target supplies:** Address spaces and the calling convention for buffers. Facts: `Design.software.address_spaces`, `Design.software.programming.ingress`.
- **Evidence it worked:** Descriptor overhead, copies, and pointer and lifetime checks.
- **Risks:** Building a descriptor does not prove ownership or that no copy is needed.

## Practical notes

- Read the callee's calling convention and descriptor layout from the design's address spaces and the generated ABI, not from a sample call.
- Pass immutable buffers by reference once per session; rebuild only what changes per call.
- Keep device-visible buffers aligned as the transfer engine requires, so no bounce copy is needed.
- On non-coherent memory, the boundary is where clean and invalidate belong (see `communication/coherence`).

## Correctness hazards

- Descriptor layout assumed instead of observed.
- A copy hidden behind a descriptor rebuild.
- Buffers freed or reused while the device still reads them.

## Anti-patterns

- Inferring ownership from descriptor construction.
- Hardcoding descriptor offsets or field widths.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
