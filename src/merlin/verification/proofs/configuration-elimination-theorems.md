# Configuration elimination theorems

[configuration.lean](../../../../lib/transformations/target/common/loops/configuration.lean) proves the pass that drops repeated configuration writes from straight-line kernels, and its two checkers. All four theorems hold for every input, under the [semantics of command kernels](semantics-of-command-kernels.md).

## The pass is correct

For an adapter whose effects are valid `ConfigurationEffects` (`Adapter.WellFormed`): if `eliminate_redundant_configuration` returns a kernel, that kernel behaves like the input in every world, from every configuration and hidden state.

```lean
theorem eliminate_correct {a : Adapter} (wf : a.WellFormed) {k k' : Kernel} {enabled : Bool}
    {maxCalls maxFields : Int} {report : Report} (h : eliminate k a enabled maxCalls maxFields = .ok (k', report))
    {H : Type} (W : World H) (σ : Config) (hidden : H) :
    k'.observe W a.effect σ hidden = k.observe W a.effect σ hidden
```

## The rewrite checker is sound

If `verify_configuration_rewrite original modified` accepts, the two kernels have the same observable behaviour. This is proved once for every pair of kernels, so it covers any producer of rewrites, a pass or an agent, once the checker has run on its output. Grading does not run it on rewrites an agent made, because the command-schedule entries of the library have no MLIR interface.

```lean
theorem verify_sound {a : Adapter} (wf : a.WellFormed) {original modified : Kernel} {maxCalls maxFields : Int}
    {report : Report} (h : verify original modified a maxCalls maxFields = .ok report)
    {H : Type} (W : World H) (σ : Config) (hidden : H) :
    modified.observe W a.effect σ hidden = original.observe W a.effect σ hidden
```

## The pass passes its own check

Once the pass has decoded the kernel and planned what to omit, the checker it runs on its own output never rejects it. Only a kernel that cannot be printed still fails.

```lean
theorem eliminate_accepted {a : Adapter} (wf : a.WellFormed) {k : Kernel} {enabled : Bool} {maxCalls maxFields : Int}
    {effs : List (Call × Option StateEffect)} {kept : List Call}
    (he : effects k a maxCalls maxFields = .ok effs) (hp : plan enabled [] effs = .ok kept)
    (hprint : k.textError = none) :
    ∃ report, eliminate k a enabled maxCalls maxFields = .ok ({ k with body := kept.map .call }, report)
```

## The state checker is sound

If `verify_configuration_state` accepts a kernel, then in every run each event issues with all the reads its decoded effects declare already in force, and every field of the reported `known_final_state` holds that value at the end.

```lean
theorem verify_state_sound {a : Adapter} {k : Kernel} {maxCalls maxFields : Int} {report : StateReport}
    (h : verifyState k a maxCalls maxFields = .ok report) {H : Type} (W : World H) (σ : Config) (hidden : H) :
    (∀ ev ∈ (k.observe W a.effect σ hidden).events, ReadsHold a ev) ∧
    (∀ p ∈ report.finalState, (k.observe W a.effect σ hidden).config p.1 = p.2)
```

## The statements are not empty

`Preserves pass` is the property of `eliminate_correct` for a pass given as a function. `plan_preserves` proves it for the planning loop of the pass alone, without the built-in check. Three wrong variants are refuted with a concrete kernel, adapter and world:

| Theorem | The wrong variant |
|---|---|
| `across_barriers_wrong` | Known state survives an unknown call |
| `known_field_wrong` | A write is dropped when its field is known, whatever the value |
| `keep_clobbered_wrong` | Clobbered fields stay known |

`Counterexample.removes` shows that the real pass removes a write and is accepted. The `rejects_*` theorems show that the checker rejects the output of each wrong variant.

Back: [Lean proofs](README.md)
