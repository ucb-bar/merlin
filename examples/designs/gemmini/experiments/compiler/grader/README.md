The grading tiers of this experiment are Merlin's own commands. They need no private files.

## The pipeline

`run.json` is a staged run (see "Stages" in `src/merlin/agent/README.md`): one run that first makes a compiler correct, then makes its code fast, then makes it handle a whole model. Each stage starts from the best compiler the stage before produced, and every gate of an earlier stage stays a gate.

| stage | gates | measured (the score) | confirmed once, after the stage |
| --- | --- | --- | --- |
| `functional` | `format`, `probe`, `offload`, `rtl`, `rtl-checks`, `public-phase` | nothing: the stage stops when every gate passes | nothing |
| `performance` | the same, as regression gates | `speed` (the objective: `speedup`, at least 2% better to count), `model-families`, `public-phase-speed` | `speed-rtl` |
| `full-model` | the same, plus `model-compile` | `model-sites` (the objective), `sections`, `estimate`, and the performance stage's measures | `run-fpga.json` only: `whole-phase-fpga` |

The performance stage runs 3 arms side by side for up to 3 generations. Each arm gets one line of direction: data movement and tiling; scheduling and fences; fusion and residency. Its rounds are graded in the background (2 lanes, an author at most 1 round ahead), the losing arms' reports feed one integration run per generation, and a winner that fails its confirmation gets a repair run of at most 2 rounds. The full-model stage is one arm. Both later stages brief at feedback level `performance`, so the author sees cycles per program, labelled with engine and fidelity.

The held-out tiers (`"final": true`) belong to no stage. Once the last stage has finished, they grade its result once, on the run's evaluation seed, and `stages.json` records them under `final`; they decide nothing. `study.json` (the level study) runs the `functional` stage in every arm, with the same held-out tiers at the end.

## Which simulator, and why

Two simulators run Gemmini programs here:

- **gsim** (`cycle-accurate`): the GemminiRocketConfig RTL, compiled to C++. It is the judge of correctness. It is slow: about 3,300 cycles per second plus about 7 s per program.
- **Annotated Spike** (`spike-timing`, `cycle-approx`): Spike with a timing model. It is 46 to 210 times faster than gsim and estimates cycles. Its model is calibrated against gsim: on 789 programs of four compiler lineages, the error on lineages held out of the fit is median 2.7-7% and p95 8.6-16.8%, and at least 97% of program pairs are ordered as gsim orders them (before calibration the gemmini-mlir-backed compiler was overestimated by 28% and the weight-stationary lineages underestimated by 10-22%; now every version's bias is within 7.5%). See `examples/designs/gemmini/sims/README.md`.

Annotated Spike had two gaps as a judge of correctness. The first is fixed; the second still holds:

1. **It rejected code the RTL runs (fixed).** Chipyard's Gemmini Spike library decoded local addresses differently from the RTL. A compiler from an earlier EL2 run uses the no-op address form `0xE0007FFF`, which the RTL ignores and that library indexed, so Spike crashed: the compiler passed every RTL run and failed every Spike run. Both Spike levels now load spike-timing's vendored `libgemmini.so`, which decodes local addresses as the RTL's `LocalAddr` does, and the timing provider shares the decoder. The same EL2 compiler now passes 16 of 16 programs at `functional`, `cycle-approx` and `cycle-accurate` alike, and 255 distinct address-form programs pass on Spike.
2. **It passes code the RTL fails (still true).** Spike executes each Gemmini command at once, so it cannot see a race between the accelerator and the host: a compiler that returns without its final fence passes on Spike (9 of 9) but not on the RTL (7 of 9). That is why `rtl-checks` gates `fence_before_return`.

The tiers are set as follows:

- `rtl` (3 programs) checks correctness on Annotated Spike (`cycle-approx`); a program Spike crashes on, hangs on or cannot run is rerun on gsim (`--escalate cycle-accurate`) and judged there. `public-phase` (one small phase) still runs on gsim, because whole-phase grading has no escalation yet; it is the only in-loop gsim tier besides escalations.
- `rtl-checks` gates `fence_before_return` and `output_store_coverage` (`--gate`). These read the command stream, so they catch a missing fence or an unstored output that Spike would pass.
- Every number that scores a version comes from Annotated Spike: `speed`, `model-families`, `public-phase-speed`, `model-sites`, `sections`, `estimate`. These are measure tiers: they never fail a version.
- A program Annotated Spike crashes on (a trap, crash or hang) is run again on gsim (`--escalate cycle-accurate`): it is judged there and left out of the speedup, never failed for Spike's sake.
- A program Annotated Spike runs correctly but cannot time (loop FSMs, output-stationary dataflow, about 4% of large programs in a "cold write" case) is neither a failure nor free. It passes, it is left out of the speedup (taken over the programs both versions were timed on), and the verdict (`metrics.untimed`) and the author's brief name it.
- Before a performance winner is accepted, `speed-rtl` checks the gain on gsim: 4 fresh programs, and the winner must be at least as fast as the stage's starting compiler (`--min-speedup 1.0`). The Annotated Spike report recommends confirming on gsim only when the predicted gain is within the model's error (calibrated: median 3-7%, p95 up to about 17% on a lineage held out of the fit). A config cannot express that condition, so the confirmation always runs; it costs about 90 s.
- Full models are never run on gsim (hundreds of CPU-hours for ResNet-50). They are scored on Annotated Spike and confirmed on the FPGA.

**The Spike fixes have landed** (the libgemmini address-decoding patch and the timing provider's address decoder, with the fence check already gating). `rtl` has moved to `cycle-approx` with escalation to gsim; `public-phase` follows once whole-phase grading can escalate. gsim is then used only for the final `cycle-accurate` tier, those escalations, the confirmations and a periodic calibration batch.

## The tiers

Wall times are one run of each command against the Gemmini fixture compiler (`tests/unit/oot/gemmini_fixture.py`), with a copy of it as the baseline, on this host, run by hand as the grader runs them. For the ResNet-50 site tiers the fixture's copy declared the bundle recipe's epilogue in `global-opt/quantization/schemes.json`, which it otherwise does not consume. The fixture lowers only the product families (`matmul`, `matmul_bias`, `matmul_chain`) and refuses every model family and whole phase at compile time; that is expected, since those tiers test real compilers, so their times there are a lower bound.

| tier | stage, role | simulator | what | wall time (fixture) |
| --- | --- | --- | --- | --- |
| `format` | all stages, gate | none | `merlin oot check`: layout and compiler-not-library rules, with the design's case names forbidden in code; one fresh program of every family the manifest accepts (dimensions up to 32) is compiled in the sandbox and every stage IR is scanned for the instructions the design forbids (`LOOP_WS`, `LOOP_CONV_WS` and their configuration commands, `compiler_use` in `spec/isa.py`), as `gemmini_isa` ops or encoded `.insn`/`.word` lines. It also fails when `dialect/isa/machine.json` was generated from another ISA than the design's | 0.4 s |
| `probe` | all stages, gate | none | `merlin oot probe`: 6 fresh `matmul` and `matmul_chain` programs compiled through every level | 1.2 s |
| `offload` | all stages, gate | Spike, no accelerator model | `merlin oot offload`: 3 fresh product programs (dimensions up to 16) run with every RoCC command counted and skipped; a program fails when it issues none, or when half or more of its outputs are right without them. It stays on the product families: after ReLU most outputs are zero, and `pool` has no product | 0.9 s |
| `rtl` | all stages, gate | Annotated Spike, escalating to gsim | `merlin oot run --fidelity cycle-approx --escalate cycle-accurate`: 3 fresh programs from `matmul`, `matmul_chain` and `residual` (dimensions up to 16), every output element compared with Merlin's reference | 95 s (2/3: the fixture refuses `residual`) |
| `rtl-checks` | all stages, gate | Spike, no accelerator model | `merlin oot rtl-checks --gate fence_before_return,output_store_coverage`: the command streams of 3 fresh `matmul`, `matmul_chain`, `residual` and `conv` programs, checked against the RTL facts (`MERLIN_RTL_FACTS`). The two gated rules fail the tier; the others (legal funct, scratchpad and accumulator bounds, configuration before use, forbidden instructions) are reported to EL4 arms only (`--min-level 4`) and never gate | 1.0 s (passes; the fence-less fixture fails it with 3 findings) |
| `public-phase` | all stages, gate | gsim | the small int8 frontend fixture phase (three contractions and the host operations between them), compiled whole and compared with its captured golden: integers byte for byte, floats under `merlin.verification`'s float policy. A forbidden instruction in its compile fails it | 1.1 s (refused) |
| `model-compile` | full-model, gate | none | `merlin oot qualify --whole-phase --compile-only` on ResNet-50 (`$MERLIN_BUNDLE_RESNET50`): every phase compiled whole and linked against the harness, nothing executed | 14 s (fails: the fixture refuses whole phases) |
| `speed` | performance and full-model, measure (performance objective) | Annotated Spike | `merlin oot run --fidelity cycle-approx --baseline-from-env`: 24 programs from all three product families, dimensions up to 48, on a fixed development seed (20261130), so every round and every version is scored on the same programs. `metrics.speedup` is the geomean over the stage's starting compiler | 4.9 s (24/24 correct, 2 untimed) |
| `model-families` | performance and full-model, measure | Annotated Spike | the same on 10 programs of the families cut from ResNet-50: `conv`, `residual`, `pool`, `fc`, `block` (dimensions up to 32) | 5.3 s (0/10: refused) |
| `public-phase-speed` | performance and full-model, measure | Annotated Spike | `public-phase` again at `cycle-approx` with the baseline: its estimated cycles and speedup | 1.5 s (refused) |
| `model-sites` | full-model, measure (full-model objective) | Annotated Spike | `merlin oot qualify --sites all --max-macs 0 --baseline-from-env`: every one of ResNet-50's 54 contraction sites, on the operands the model feeds it, against the baseline | 205 s (54/54 correct, 2.2 million estimated cycles geomean; the baseline is a copy, so its identical ELFs were simulated once: a different baseline costs up to twice the CPU) |
| `sections` | full-model, measure | Annotated Spike | `merlin oot sections grade --granularity block`: each unique section of ResNet-50 (11 of them) run once on its captured operands; the composed estimate is the sum of each section's cycles times its multiplicity | 34 s (refused) |
| `estimate` | full-model, measure | Annotated Spike | `merlin oot sections grade --stitched`: one program per phase running each unique section once in model order; the model's cycles apportioned by work, so the hand-offs between sections are timed too | 42 s (refused) |
| `speed-rtl` | performance, confirm | gsim | `merlin oot run --fidelity cycle-accurate --baseline-from-env --min-speedup 1.0`: 4 fresh product programs (dimensions up to 24), every output checked, and the winner at least as fast as the stage's starting compiler | 88 s |
| `probe-final` | held out | none | 32 programs from all three product families, on the evaluation seed | 5.6 s |
| `offload-final` | held out | Spike, no accelerator model | `offload` on 4 product programs (dimensions up to 24) | 1.2 s |
| `cycle-accurate` | held out | gsim | 4 programs from `matmul`, `matmul_bias`, `matmul_chain` and `residual` (dimensions up to 24) | 4.7 s (3/4: refused `residual`) |
| `model-families-final` | held out | Annotated Spike | `model-families` with 20 programs, dimensions up to 48 | 4.7 s (0/20: refused) |
| `model-blocks` | held out | Annotated Spike | `merlin oot qualify --blocks --sites 3`: 3 of ResNet-50's real residual blocks (convolutions, epilogues, residual add, ReLU) on the model's operands | 14 s (0/3: refused) |
| `model` | held out | Annotated Spike | every contraction site of `$MERLIN_QUALIFY_BUNDLE` (`--sites all --max-macs 0`) | 169 s on ResNet-50 (54/54) |
| `whole-phase` | held out | Annotated Spike | every phase of `$MERLIN_QUALIFY_BUNDLE` compiled whole and executed, every result byte compared | 14 s on ResNet-50 (refused) |
| `whole-phase-fpga` | full-model confirm, `run-fpga.json` only | FireSim | `merlin oot qualify --whole-phase --fidelity fpga-sim --max-cycles none` on ResNet-50: the confirmed full-model number | not submitted; outside a final tier the engine refuses before any work (exit 2), which checks the command |

`matmul_bias` is still held out of the correctness gates: only `speed`, `speed-rtl` and the held-out tiers draw it.

## Model bundles

The full-model tiers read ResNet-50 int8 from `MERLIN_BUNDLE_RESNET50` (`--bundle-env`; set it in the environment or the design's `.env`); the held-out `model` and `whole-phase` tiers read `MERLIN_QUALIFY_BUNDLE`. Without the bundle a tier is a grader error, not a failing compiler. The only ResNet-50 bundle in the current format is `out/gemmini-experiment/evaluation/resnet50` (model2MLIR c3eb306; 163 arguments, 26.3 MB), which another session also uses: read it, never write into it. TinyLlama and SmolVLA captures exist only in an older format and must be captured again before they can be graded.

## The FPGA confirmation (`run-fpga.json`)

`run.json` never touches the FPGA. `run-fpga.json` is `run.json` with one more tier, `whole-phase-fpga`, which confirms the full-model stage's winner once (a unit test keeps the two files otherwise identical). It is `"final": true`, so the engine accepts it (`MERLIN_FINAL=1`), and `"exclusive": "fpga"`, so it holds the machine's single F2 and runs at most once per stage. It compiles each ResNet-50 phase whole and runs it on the Gemmini FPGA with no cycle limit (`--max-cycles none`; FireSim's own limit cannot exceed 2^31 cycles). It allows 4 hours: about 8 minutes for a job, plus the run.

- **Enable:** `python -m merlin.agent run examples/designs/gemmini/experiments/compiler/run-fpga.json`. Check `fpga-status` first: a busy F2 is a grader error.
- **Disable:** use `run.json` (the default, and what `study.json` runs).

Known limits (from the FireSim whole-phase notes): the FPGA's stall watchdog kills a run that prints nothing for 15 minutes, and the harness prints nothing until `forward()` returns, so a model phase longer than about 15 minutes (SmolVLA's `prefix_encode`, about 128 billion cycles) would be killed; ResNet-50 is far shorter. Its cycles are FPGA cycles (4 MB LLC, DDR3), not comparable with gsim's or Annotated Spike's.

## Comparing finished compilers

To compare finished compilers with exact cycles, grade them together: `merlin oot run <run>/oot.git@performance <run>/oot.git@full-model --fidelity cycle-accurate --seed S`. Both get the same programs and inputs, each gets the verdict it would get alone, and the output puts their cycles side by side. `merlin oot qualify A B ...` does the same on a model's sites or (`--whole-phase`) phases (see "Grading several versions together" and "Model qualification" in `docs/oot-repository-format.md`).

The `rtl-checks` tier's advisory part is the historical EL4 feedback treatment: a study gives every arm the same grader, so its `--min-level 4` shows the advisory rules to EL4 arms only, while the two gated rules apply to every arm. It needs the RTL facts in `MERLIN_RTL_FACTS` on the grading host at every level; without them the tier is a grader error.
