Improve the dense lowering in this functional Gemmini compiler. Derive tile
sizes from the original contraction and target resources. Explore whether
separating buffer ownership from completion lets current computation and
future transfers share an issue epoch safely.

The compiler puts one counted command routine per placed product in its
`commands` stage. Add ordered passes after that stage in
`dialect/transforms/pipeline.json`. Inspect the stage and pass receipts from
your own compilations. Use the checking tools provided by your grant.

Use the assigned public witnesses and the available tools. Save exact command
and numerical checks before timing a change. Record the first candidate to
reduce cycles by at least 10% relative to the qualified seed, counting time
through grading. Keep the applied schedule and compile receipt when the
compiler emits them.

Promote a reusable rule that applies automatically to new input programs.
Preserve observable results and take a safe route when resource or completion
premises fail. Use no expert kernels or FSM loop commands.
