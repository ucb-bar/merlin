# Run one binary on several simulators

You can run one ELF on several engines and compare what each reports. The ELF must implement Merlin's self-checking harness, so take one from a build record together with its digest:

```sh
merlin runtime run-elf "$ELF" --target gemmini --engine spike-timing \
  --engine gsim --sha256 "$DIGEST" --out "$RUN/replay"
```

`elf-replay.json` records the build identities, correctness and the cycles of each timed engine.

`merlin runtime trace-grouped-elf` records the commands a grouped call issues and gives no timing. `merlin runtime run-flat` replays a flat program, an image with a load map in place of ELF headers, and checks function only.

Next: [Run experiments](../11-run-experiments/README.md)
