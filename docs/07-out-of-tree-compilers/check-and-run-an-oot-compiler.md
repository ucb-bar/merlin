# Check and run an OOT compiler

Each `merlin oot` command gives a different kind of evidence about an [OOT compiler](README.md). After this page you can pick the command for your question.

| `merlin oot` command | What it shows |
|---|---|
| `check REPO` | The layout and the manifest are consistent |
| `probe REPO --seed 7` | Generated programs compile through every level |
| `run REPO --fidelity cycle-approx --seed 7` | Compiled programs compute the right outputs, with [modeled cycles](../10-run-programs/README.md#engines-and-modeled-cycles) |
| `offload REPO` | The outputs depend on accelerator computation |
| `rtl-checks REPO` | Completion and stores in the command trace are in order |
| `qualify REPO --bundle BUNDLE --whole-phase` | Whole phases of a model match saved outputs |
| `grade-images REPO --panel PANEL` | The same for a compiler that returns device images |

`probe` and `run` draw programs of the accepted forms, so the compiler meets shapes it has not seen. Use the same seed and engine when you compare two revisions:

```sh
merlin oot run "$OOT" --fidelity cycle-approx --seed 7
```

`offload` exists because a compiler can pass every **numerical check** by computing on the host.

Integer outputs have to be equal to those of PyTorch. BF16 and FP8 outputs need a relative L2 error of at most 1/16 and a cosine of at least 0.998, because a device rounds in other places than PyTorch. FP32 outputs keep a limit of 0.001.

`grade-images` needs a panel, which names the placed programs:

```sh
merlin oot lower "$OOT" --bundle "$BUNDLE" --design "$SPEC" --out "$OUT/lowered"
merlin oot prepare-image-panel --design "$SPEC" --runner "$RUNNER" \
  --case mlp "$OUT/lowered/$PROGRAM/interface.mlir" "$BUNDLE" "$PROGRAM" --out "$OUT/panel.json"
merlin oot grade-images "$OOT" --design "$SPEC" --panel "$OUT/panel.json" \
  --checker "$CHECKER" --runner "$RUNNER" --out "$OUT/graded"
```

Adjacent device calls form one image, and the reference interpreter runs the host operations between them. Each image has to return the exact bytes that the spec gives. `$RUNNER` is the simulator and `$CHECKER` a Python file whose `check` function runs one image on it.

`qualify --limit-host-work` limits the host's share of a program. The software view of a design may state `host_work_limits`, which replace the defaults: `arithmetic_per_element` (1.0), `float_per_element` (0.25) and `data_bytes_per_output_byte` (0.5). A limit that it leaves out keeps its default.

A simulator that reaches the time limit gives no result. The verdict marks that check `"passed": null` and names it in `not_measured`. It is not a failure and never a pass. Run it again with a longer `--timeout`.

Next: [Compiler optimizations](../08-compiler-optimizations/README.md)
