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

`probe` and `run` draw programs of the accepted forms, so the compiler meets shapes it has not seen. Use the same seed and engine when you compare two revisions:

```sh
merlin oot run "$OOT" --fidelity cycle-approx --seed 7
```

`offload` exists because a compiler can pass every numerical check by computing on the host.

Next: [Compiler optimizations](../08-compiler-optimizations/README.md)
