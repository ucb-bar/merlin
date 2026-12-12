# One Atlas MXU0 product

This experiment asks a compiler agent to lower one captured 32×32 FP8 matmul to a device image. The [task](task.md) defines the arithmetic, DRAM layout and compiler interface. Both xDSL conversions start empty. The experiment scores functional correctness only.

## Prepare without running an agent

From the Merlin root, use the [AtlasCore extraction](../../README.md#rtl-facts) for the revision in `spec/public/config.py`. Set `MERLIN_EXT_PENGUIN` and `MERLIN_PENGUIN_MODEL` to the pinned [Penguin checkout and release binary](../../sims/README.md). Use a fresh directory.

```sh
src=examples/designs/atlas/experiments/compiler
kit="$TMPDIR/atlas-mxu0"
merlin oot sims --target atlas --check
python "$src/prepare.py" --facts out/tools/circt/atlas --out "$kit"
python -m pytest -q "$kit/starter/tests"
```

Preparation exports the design, checks it against RTL facts and generates a starter for inspection. The compiler loop creates its own workspace from the same configuration. The ordered FP8 support probe publishes the capture, physical candidates, virtual dispatch search, pinned virtual plan and public operands in `public/`. Both the agent and the OOT driver can read these files alongside the public source. The independent golden stays with the evaluator.

## Check privately

Keep saved images, reference repositories and prior runs outside the experiment. Set `MERLIN_AGENT_DENY` to their colon-separated absolute paths. For the optional regression controls, point the fixture variable at a private validated capture containing `program.bin` and `stages/isa.mlir`.

```sh
MERLIN_ATLAS_MXU0_FIXTURE=/private/control python -m pytest -q "$src/grader/test_grade.py"
python -m merlin.agent doctor "$kit/run.json"
```

Require both sandbox checks to pass before launching. A missing sandbox is a setup error (exit 2). The grader compiles once, independently re-encodes the ISA and runs only the verified bytes in Penguin. It chooses fresh operands after compilation. Each execution must use MXU0, write all 1,024 BF16 words exactly and preserve both guard lines. The golden comes from Merlin's independent numerical reference.

## Launch separately

```sh
python -m merlin.agent run "$kit/run.json" --run-dir "$TMPDIR/runs/first"
```
