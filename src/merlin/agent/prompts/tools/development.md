Use `development_guides()` to list guides whose hardware requirements match the design. Read a guide with `development_guides(id=...)` and check its program prerequisites in the current IR.

Use `development_choices()` when it is listed to inspect the prepared development model's legal dispatches. Pass a site ID, such as `matmul_0`, for its alternatives and covers. For a capture with multiple phases, include `program`, such as `prefill`. Rewrites that change the graph require a fresh search. Compare candidates through numerical execution and timing before selecting a policy.

Start with `host_gaps`. Each entry groups baseline host sites with a missing backend route and no admitted device alternative. Inspect its `example` with `program` and `site`. Verify lowering, device work and output values before advertising the form. Recompile to check the new placement.

For outlined `dispatch_elementwise`, name the mappings you implement in `merlin-oot.json` under `elementwise_mappings`. Omitting the list claims all elementwise mappings. Check each implementation on a probe and in its surrounding graph. A high device MAC fraction can coexist with expensive host work between contractions.

Inspect `connections_to_check` by site or program for producer exits, layout changes and other consumers. Check `admitted` on both routes. A source edge alone gives no permission to retain a value. Prove the layout, precision, lifetime and completion at the consumer, and preserve every observable use.

Inspect `reductions_to_check` by program even when every placement site runs on the device. An unmatched reduction can have no site. Check the scalar body and input types before proposing a rewrite.

Use `program` and `site` to inspect a public case. The first page samples different routes. Increment `page` while `has_next_page` is true. Check `component_covers` for search limits. `requires_backend_support` identifies regions missing a form or schedule in the initial backend. Implement and verify the lowering before declaring support.

For tile residency, pass `program` and omit `site`. Page through `tile_residency` to inspect producer and consumer pairs separately from site choices.

Compare the separate calls with grouped and split covers. `concat_bytes` is the input volume of logical concatenations. Inspect buffer copies, executed loads, fences and whole-program cycles to decide if grouping helps. A smaller dispatch count alone does not establish a gain.

Check `activity.static_host_copies` after bufferization. Its known payload counts each statically sized copy once, even in a loop. Compare with `activity.traffic_bytes.host_data` for measured host reads and writes, including non-copy traffic. Check the selected dispatches too. A policy can leave products separate when packing would drop a required readout.

Use the same public case ID for inspection and replay. The source in `public-tests/` precedes placement. Check the outlined function in `development_witness(case=...)` and compare its ABI with your emitted loads and stores. For a collapsed view, the reassociation groups describe exactly which axes are merged. Flatten each group separately to preserve untouched axes. A plain contraction cannot verify a biased or narrowed result. Replay the actual biased case and check command evidence.

For an isolated replay, set `placement.automatic.covers[program_key][component_first_site]` to a returned `option` ID in the trial snapshot. Record which arithmetic, layouts, and storage conditions make it legal, and which workload shapes benefit.

For promotion, remove the replay overrides and publish reusable transforms and placement rules in the repository's shared pipeline and fusion policy, or in its combined `global-opt/plan.json`. Use `placement.automatic.fusion` to prioritize supported region types under shape and reuse constraints. Run the normal compiler on fresh captures and compare correct whole-program results on the pinned engine. For weight reuse, check which weight loads and fences the executable issues.

When replay is listed, call `development_replay(case=..., wait=false)` with an ID from the stage brief. The broker snapshots the compiler. Use `development_status` or `development_result` to collect numerical checks, estimated cycles, and modeled command counts from the pinned timing engine. For the shared-weight family the result also includes independently traced weight loads and fences. Compare both counts across shallow and deep reductions before selecting a residency policy. Compare passing replays for the same case before and after a change. The grader evaluates compiler promotion separately.

Check `activity.static_host_fp_contractions` for strict floating-point reductions left on the host. Compare `macs` with `blocked_macs` for static coverage. Test `contraction_lanes` in `runtime/host.json` on the same cases. The pass groups up to that many adjacent columns, preserving each reduction order. A narrower row uses its actual width. A single column stays scalar.

When available, call `development_checkpoint()` as soon as a coherent compiler change is ready.
Keep working while public cases from different assigned families run. Repeat to cover unseen
cases from the same snapshot. Use `family=...` for a focused pass or `knob=...` to compare
one declared parameter on identical inputs. With `explore=true` the broker chooses
the least explored declared parameter that fits the budget. It compares the selected
value with each discrete alternative or the endpoints of a numeric range. It uses
spare CPU slots and never changes the workspace or promotes a result. The default batch scales with the session’s job lanes, from four to twelve replays.
Collect each job with `development_result(job=...)` before ending the turn. Implement a
winning policy in the compiler and submit the source for independent grading.
