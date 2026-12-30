# Loop configuration hoist theorems

`configuration_loops.py` moves the leading run of pure configuration writes of a loop to just before the loop. [configuration_loops.lean](../../../../lib/transformations/target/common/loops/configuration_loops.lean) proves its checker sound, under the [semantics of command kernels](semantics-of-command-kernels.md).

## What the checker requires

`verify_loop_configuration_rewrite` matches the actual output against the original. Every call and loop is kept. Each moved prefix:

- is a prefix of the body of its loop,
- is pure and does not mention the loop variable,
- comes from a loop that runs, and
- has its facts preserved by every remaining statement of the body, nested loops included (`_invariants`).

## The theorems

`verify_sound`: if the checker accepts `actual` as a rewrite of `original`, the two have the same observable behaviour. It is proved for every pair of kernels with loop nests.

```lean
theorem verify_sound {a : Adapter} (wf : a.WellFormed) {original actual : Kernel}
    {maxCalls maxFields maxDepth : Int} {report : Report}
    (h : verify original actual a maxCalls maxFields maxDepth = .ok report)
    {H : Type} (W : World H) (σ : Config) (hidden : H) :
    actual.observe W a.effect σ hidden = original.observe W a.effect σ hidden
```

`hoist_correct`: whenever `hoist_loop_configuration` returns a kernel, it runs the same as its input. The pass returns only what its checker accepted.

`run_hoist`, in `semantics.lean`, is the loop argument. A prefix that updates the configuration by a fixed idempotent function may run once before a loop that runs at least once, if every remaining iteration preserves what it establishes. `run_hoist_loop` instantiates it for the pass.

## The statements are not empty

All of these use a concrete adapter and world:

| Theorems | Show |
|---|---|
| `Counterexample.hoists` | The pass hoists, and the checker accepts |
| `nested_lift_differs`, `earlier_lift_differs`, `padded_differs` | Each wrong output changes what the kernel does |
| `rejects_nested`, `rejects_earlier`, `rejects_long_prefix` | The checker rejects each of them |
| `keeps_nested`, `keeps_earlier` | The pass does not produce them |

The first two wrong outputs are the counterexamples of the [configuration hoist primitive](configuration-hoist-primitive.md). The third is a moved prefix that is longer than the loop body it came from. A checker that pairs the two with `zip` accepts it.

Back: [Lean proofs](README.md)
