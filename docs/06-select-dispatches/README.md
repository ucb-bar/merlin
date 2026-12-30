# Select dispatches

A product and its bias can run as two dispatches or as one. Either version may be faster once **host work**, copies and waits count. Automatic selection derives every legal choice from the computation and the design and measures whole programs. By default it keeps the baseline until a measurement confirms a better plan. This guide is for compiler authors who tune placement and for evaluators who replay a selection. It builds on [lowering](../05-lower-a-program/README.md).

## List the choices

Enumerating the choices needs no simulator. On the [lowering example](../05-lower-a-program/README.md):

```console
$ bundle=tests/fixtures/frontend/int8
$ spec=examples/designs/gemmini/spec
$ merlin lower "$bundle" --design "$spec" --auto-dispatch --out out/dispatch-example
dispatch selection awaiting_measurements, 0/4 representative comparisons measured
```

```text
matmul_0    3 options ─┐
matmul_1    2 options ─┼─→ 3 baseline dispatches
matmul_2    2 options ─┘   4 comparisons queued, 0 measured
```

None of the four comparisons has been measured, so the selection equals the baseline.

## Replay a selection

The command also writes `selected-plan.json`, a [plan](../05-lower-a-program/steer-lowering-with-a-plan.md) that pins the selection:

```json
{"schema": "merlin.plan", "transforms": [],
 "placement": {"automatic": {"selections": {"4a976d0d…": ["ab60a934…", "bfbc3a2d…", "8277228b…"]}}}}
```

Pass the file with `--plan` to reproduce the selection on the same bundle and design.

## Read the search record

`forward/dispatch-search.json` holds everything the search considered. Start with `trial_queue`, the whole-program comparisons still to measure:

```json
{"baseline": "6c17b85d…", "option": "73213b2d…", "rank_in_component": 0,
 "device_op_delta": 0, "device_dispatch_delta": 0, "fusion_modes": ["direct_convolution"]}
```

This trial would replace the plain product of `matmul_0` by a whole **convolution**. It changes neither the number of device operations nor the number of dispatches, so only a measurement can rank it.

[How the search proceeds](order-of-the-dispatch-search.md) explains the order of this queue. The record also lists `components` (alternatives that compete for the same sites), `refusals` ([why a candidate is not legal](legal-dispatch-candidates.md)) and `host_reductions`, the reductions left on the host. Check the last even when every site has a device alternative: the example has three. A program with bound tiles also lists [reuse edges](keep-an-operand-on-the-device.md).

## Compare host, device and split placements

Each modeled contraction lists useful MACs and, when its mapping declares an M, N, K tile, the MACs needed to run every tile in full. Their ratio estimates shape efficiency. Two 8×16 by 16×16 products sharing weights each fill half a 16×16×16 tile. Stacking the rows fills one tile and adds packing work. Compare the time to the last observable output.

Save this illustrative plan as `out/platform.json`. Replace the rates with measurements for the intended precision, memory hierarchy and invocation protocol before using the predictions.

```json
{
  "schema": "merlin.plan",
  "placement": {"automatic": {"platform": {
    "parallel": false,
    "units": {
      "host":    {"macs_per_ns": 4,  "elements_per_ns": 16, "bytes_per_ns": 128, "launch_ns": 2},
      "gemmini": {"macs_per_ns": 64, "elements_per_ns": 16, "bytes_per_ns": 128, "launch_ns": 2}
    },
    "links": {
      "gemmini": {"resource": "bus", "bytes_per_ns": 128, "latency_ns": 2}
    }
  }}}
}
```

```sh
merlin lower tests/fixtures/frontend/int8 --design examples/designs/gemmini/spec \
  --plan out/platform.json --out out/placement
```

Inspect `out/placement/forward/dispatch-search.json` under `cost_search`. The planner walks the live SSA dependencies, charges host work and packing, and models a host round trip for each device call. Each compute event takes the larger of local memory time and arithmetic time. Each link **transfer** takes latency plus bytes divided by bandwidth. Units processing FP32 products require `fp32_macs_per_ns`.

```text
host launch → copy in → device product → copy out ─┐
host product ──────────────────────────────────────┴→ host add
```

With `parallel: true`, each resource processes ready events in order. Devices sharing a link name contend in both directions. Follow `critical_path` through `events` to see which dependency or prior use delayed the result. This mode proposes a placement for verification. The synchronous runtime makes no overlap guarantee. With `parallel: false` and no runner, the compiler can select the lowest estimated serial time directly (`analytical_serial`). With a runner, promotion requires a measured whole-program win.

The search tries changes across components, keeps improvements after repricing the graph, then explores combinations up to `max_plans` (default 256). Check `complete` and `unpriced`. Unknown costs can prevent comparison. Completeness refers only to enumerated legal covers under this resource model. The model assumes a single host queue, fixed rates and host-visible results at each dispatch.

## Pages in reading order

1. [Legal dispatch candidates](legal-dispatch-candidates.md)
2. [Order of the dispatch search](order-of-the-dispatch-search.md)
3. [Measure dispatch candidates](measure-dispatch-candidates.md)
4. [Keep an operand on the device](keep-an-operand-on-the-device.md)

Next: [Legal dispatch candidates](legal-dispatch-candidates.md)
