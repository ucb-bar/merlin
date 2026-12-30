Use `development_guides()` to list guides whose hardware requirements match the design. Read a guide with `development_guides(id=...)` and check its program prerequisites in the current IR.

When `development_team` is available, check peer activity before editing shared code. Publish your intent with `development_team(topic="movement", phase="testing")` using the applicable topic and phase. Updates arrive on your next tool call. Keep working independently. An integration notice does not change your checkout.

Call `development_choices()` for the public program index. Follow `has_next_page` with `page=1` and so on. Use `development_choices(program=...)` to inspect legal dispatches and host gaps. Pass a returned site ID for its alternatives and covers. For a capture with multiple phases, include the corresponding `program`. Rewrites that change the graph require a fresh search. Compare candidates through numerical execution and timing before selecting a policy.

Start with `host_gaps`. Each entry groups baseline host sites with a missing backend route and no admitted device alternative. Inspect its `example` with `program` and `site`. Verify lowering, device work and output values before advertising the form. Recompile to check the new placement.

For outlined `dispatch_elementwise`, name the mappings you implement in `merlin-oot.json` under `elementwise_mappings`. Omitting the list claims all elementwise mappings. Check each implementation on a probe and in its surrounding graph. A high device MAC fraction can coexist with expensive host work between contractions.

Inspect `connections_to_check` by site or program for producer exits, layout changes and other consumers. Check `admitted` on both routes. A source edge alone gives no permission to retain a value. Prove the layout, precision, lifetime and completion at the consumer, and preserve every observable use.

Inspect `reductions_to_check` by program even when every placement site runs on the device. An unmatched reduction can have no site. Check the scalar body and input types before proposing a rewrite.

Use `program` and `site` to inspect a public case. The first page samples different routes. Increment `page` while `has_next_page` is true. Check `component_covers` for search limits. `requires_backend_support` identifies regions missing a form or schedule in the initial backend. Implement and verify the lowering before declaring support.

For tile residency, pass `program` and omit `site`. Page through `tile_residency` to inspect producer and consumer pairs separately from site choices.

Compare the separate calls with grouped and split covers. `concat_bytes` is the input volume of logical concatenations. Inspect buffer copies, executed loads, fences and whole-program cycles to decide if grouping helps. A smaller dispatch count alone does not establish a gain.

For contractions, compare `work.useful_macs` with `work.full_tile_macs` at the declared M, N, K tile. Their ratio estimates shape efficiency if every tile runs in full. Grouping can change this ratio and add packing. Check the emitted commands. For independent branches, compare the last observable result across legal placements. Include host work, transfers and shared resources. Only credit overlap supported by the runtime and confirmed by measurement.

A device dispatch can spend most of its time on scalar setup. Compare the same invocation before and after a change. `issue.other_per_custom` counts all retired instructions except custom instructions, divided by custom instructions. For one directly returned dispatch, `output_cost.write_ratio` compares device writes with the logical result size. High ratios warrant checking temporary buffers, narrowing and extra copies. Verify the stores in a command trace.

Use `static_device` to locate scalar clipping and address arithmetic in the emitted IR. These are static sites. Check executed branches and divides before tuning. Look for invariant command fields, constant address increments and a full interior with a separate boundary path. Derive the split from the index maps and check tails, dilation and observable consumers.

For an indexed window, read `window.padding_by_side` on the placed dispatch. Compare the logical input size, any expanded temporary and the number of executed transfers. A direct dispatch can still gather one element at a time. Check whether the declared mover can combine adjacent positions and whether independent output columns can share those reads. Preserve padding and completion at every boundary.

Check `activity.static_host_copies` after bufferization. Its known payload counts each statically sized copy once, even in a loop. Compare with `activity.traffic_bytes.host_data` for measured host reads and writes, including non-copy traffic. Check the selected dispatches too. A policy can leave products separate when packing would drop a required readout.

Use the same public case ID for inspection and replay. The source in `public-tests/` precedes placement. Check the outlined function in `development_witness(case=...)` and compare its ABI with your emitted loads and stores. For a collapsed view, the reassociation groups describe exactly which axes are merged. Flatten each group separately to preserve untouched axes. A plain contraction cannot verify a biased or narrowed result. Replay the actual biased case and check command evidence.

For an isolated replay, set `placement.automatic.covers[program_key][component_first_site]` to a returned `option` ID in the trial snapshot. Record which arithmetic, layouts, and storage conditions make it legal, and which workload shapes benefit.

For promotion, remove the replay overrides and publish reusable transforms and placement rules in the repository's shared pipeline and fusion policy, or in its combined `global-opt/plan.json`. Use `placement.automatic.fusion` to prioritize supported region types under shape and reuse constraints. Run the normal compiler on fresh captures and compare correct whole-program results on the pinned engine. For weight reuse, check which weight loads and fences the executable issues.

For a direct window, `channel_partitions` reports full tiles and a possible tail **per tap**. Check the index arithmetic on both kinds of tile. Use timings from passing checks to investigate costs early, then verify the change on the relevant performance workload.

When replay is listed, call `development_replay(case=..., wait=false)` with an ID from the stage brief. The broker snapshots the compiler. Use `development_status` or `development_result` to collect numerical checks, estimated cycles, and modeled command counts from the pinned timing engine. For the shared-weight family the result also includes independently traced weight loads and fences. Compare both counts across shallow and deep reductions before selecting a residency policy. Compare passing replays for the same case before and after a change. The grader evaluates compiler promotion separately.

Check `activity.static_host_fp_contractions` for strict floating-point reductions left on the host. Compare `macs` with `blocked_macs` for static coverage. With shared host compilation, `runtime/host.json` accepts `contraction_lanes` from 1 to 8. One leaves the original loop intact. Wider groups share loads across independent outputs and may increase register pressure. Preserve the required numerical order and measure any change on the same inputs.

An asynchronous team replay can queue other assigned cases in idle slots. Collect the requested job and the IDs in `also_submitted` together. Use `development_checkpoint()` for more cases.
Keep working while public cases from different assigned families run. Repeat to cover unseen
cases from the same snapshot. Use `family=...` for a focused pass or `knob=...` to compare
one declared parameter on identical inputs. With `explore=true` the broker chooses
the least explored declared parameter that fits the budget. It compares the selected
value with each discrete alternative or the endpoints of a numeric range. It uses
spare CPU slots and never changes the workspace or promotes a result. The default batch scales with the session’s job lanes, from four to twelve replays.
Collect the batch with `development_results(jobs=[...])`. Use `development_result(job=...)` for one detailed trace. Implement a
winning policy in the compiler and submit the source for independent grading.

In `channel_partitions`, compare `total_tiles` for separate taps with `contiguous_padded_nhwc_tiles` for a contiguous padded image. The `packed_lower_bound` ignores layout. The half-open interior bounds describe windows that need no padding. Compare `per_tap_fragments_per_image` with `nhwc_interior_only_fragments_per_image` for a split that keeps boundary taps separate. These count logical fragments before output tiling. Verify storage, rounding, transfer costs and actual command counts.

For a direct window, check `window_inputs` and `entry_weight_layouts` for runtime permutations and offline binding. `output_panels_per_image` estimates how often a group of live outputs would traverse each operand. These examples use only accumulator capacity. Verify the actual rows, other live buffers, rounding and completion before applying a schedule.

Inspect `movement` and `issue.instructions_per_mac` in the timing result. Compare device read bytes with requested bytes. Modeled read admission waits can overlap other work. For the address trace, call `development_replay(case=..., inspect_transfers=true, wait=false)` on an assigned convolution. Each verified call reports transfer sizes, repeated bytes, identical rectangles, zero fills and stores.

Compare `synchronization.observed` with `minimum_in_scope`. The latter covers only unordered row overwrites and call completion at the original command order. Other ordering constraints may still require waits. Recheck the emitted stream, outputs and timing after every change.
