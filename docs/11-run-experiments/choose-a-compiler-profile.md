# Choose a compiler profile

A **compiler profile** sets how much of Merlin an author can read and call while it writes the OOT compiler. After this page you can pick the profile for a comparison and say what each one hides.

## The profiles

| Profile | Scheduling IR and planner | Library passes |
|---|---|---|
| `native` | No Merlin compiler: the author starts in an empty workspace | Hidden |
| `framework`, `dispatch` | Hidden, so a generated `commands` compiler cannot compile | Refused |
| `planner` | Readable | Hidden, and refused by name or as an edited copy |
| `optimized` | Readable | Readable and callable |

The profile is separate from the [experiment level](README.md#experiment-levels). The level grants tools. The profile decides which source files the sandbox lets the author open, and which [library](../08-compiler-optimizations/library-of-reusable-compiler-parts.md) passes the compiler may run. Removing the `transformations` tool alone leaves the library sources of the `optimized` profile readable.

## Where it is set

A configuration of a study names a run of its protocol, and the run sets the profile. In [transformation-library.yaml](../../examples/experiments/pilots/transformation-library.yaml) the first two configurations use the default run of the protocol, `planner`, and the last two name the run `library`, which is `optimized`:

```yaml
configurations:
  - {level: 2, with: [ablation, schedule], feedback_level: profile}
  - {level: 2, with: [ablation, schedule, transformations], run: library, feedback: [library], feedback_level: profile}
```

Both compile the same generated compiler, so the pair measures what the library adds. A run file for `merlin agent run` sets the key directly:

```yaml
compiler_profile: optimized
oot: {flavor: xdsl, input: merlin.placed, design_input: DESIGN, levels: [tile, isa]}
```

`oot.design_input` names the design among `task.paths`. `oot.levels` lists the dialect levels the compiler has, and `oot.accepts` can add dispatch forms the compiler takes as input. For `merlin.placed` input, `global-opt/plan.json` in the compiler repository steers transformations and placement ([plans](../05-lower-a-program/steer-lowering-with-a-plan.md), [OOT compiler inputs and outputs](../07-out-of-tree-compilers/oot-compiler-inputs-and-outputs.md)).

## An author that writes the lowering

With `oot.author_lowering: true` the author writes the lowering itself. Under `optimized` it then reads only the library entries that a test runs on more than one design. The planner and the generated lowering stay hidden.

Next: [Configure the grading tiers](configure-the-grading-tiers.md)
