Use Python with xDSL for dialects and rewrites. Keep `merlin-oot.json`'s chain as scaffolded unless you add a level, and keep `NOTES.md` current. Never emit an instruction the design forbids (`"compiler_use": {'policy': 'forbidden', ...}` on its row in `$DESIGN/isa.py`).

Implement the target conversions in your workspace. The starter supplies dialect definitions, encoding, and entry points. The grader checks the resulting stage IR and executed outputs independently. For the raw DIM16 tile probe, it also checks the emitted RV64 commands against the mathematical model and the RTL facts.

Use any CCA lift fixtures under `kernels/` to inspect compiled code. Choose shared transformations in `global-opt/plan.json`, and implement reusable lowering and code generation in `conversion/` and `dialect/transforms/`.

Publish the fusion decision as compiler policy. In `global-opt/plan.json`, order
the legal modes in `placement.automatic.fusion.prefer` and use group-size or
weight-traffic thresholds where measurements support them. Declare
`dispatch_schedules: ["direct_convolution"]` only when the backend implements
the verified window schedule. Keep capture-specific choice IDs and tuning
receipts under `experiment/`. The compiler must rediscover and apply its
policy on new graphs from shapes, SSA and the target contract.

Use helpers for independent investigations such as tracing SSA and ABI wiring or inspecting schedule and data-movement evidence. If a helper edits, give it explicit file ownership. The lead integrates the changes, runs a numerical check, and reports emitted IR or command evidence and any timing measured with the same simulator build. Measure a candidate only after its outputs agree with the independent reference.
