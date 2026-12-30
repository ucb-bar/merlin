# Kernel collections

A kernel collection is a manifest of expert programs for the design. `merlin cca experts` checks every file against its SHA-256 and lifts each program. Only a complete lift with no unresolved effect enters `experts.json`.

## Exo

[kernels/exo.json](kernels/exo.json) pins a revision of [Exo](https://github.com/exo-lang/exo), its MIT license and two programs built from it: a matrix product and a convolution. Put the sources and the built programs under one directory and pass it as the bundle:

```sh
merlin cca experts examples/designs/gemmini/kernels/exo.json \
  --bundle "$BUNDLE" --facts out/tools/circt/gemmini --out out/experts/exo
```

Add `--verify-only` to check the files without lifting.

## Convolutions from a generated ResNet-50 program

[kernels/agentic.json](kernels/agentic.json) describes three convolutions cut out of a ResNet-50 program that an agent-written compiler produced. Their binaries are not distributed with the repository and the command cannot download them. Read the manifest as an example of a collection of binaries without sources: it lists each file with its SHA-256 and, for each entry point, the registers and buffers to set.

To lift binaries of your own, copy the manifest, replace the digests and pass the directory that holds the files with `--bundle`. When your files have other paths, pass a mapping instead:

```sh
merlin cca experts my-kernels.json --locations locations.json \
  --facts out/tools/circt/gemmini --out out/experts/mine
```

```json
{"bundle": "my-binaries", "files": {"convolution/comparison.elf": "run/forward.elf"}}
```

Paths in the mapping are relative to the mapping file and to its bundle. The manifest still pins every input by digest.
