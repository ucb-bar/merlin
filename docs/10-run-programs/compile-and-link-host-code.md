# Compile and link host code

**Host code** is everything in a program that does not run on the accelerator. After this page you can compile it and link it with device code.

## Compile and link

A standard MLIR function can call a device symbol with `func.call`. Compile both objects for the same platform and calling convention. `host.mlir` and `device.o` stand for your own files.

```sh
merlin runtime compile-host host.mlir --entry main --out out/scratch/host
merlin runtime link out/scratch/host/host.o device.o --out out/scratch/program.elf
```

With `--repo "$OOT"`, the host compiler reads the options of an OOT compiler from its `runtime/host.json`. The starter for the Gemmini example design sets only the CPU extensions:

```json
{"object_flags": ["-mattr=+zba,+zbb,+zbs"]}
```

[Host options](configure-the-host-code-build.md) explains the other keys and how to bring your own toolchain.

## Call a device image

An OOT compiler that emits a device image returns `program.bin` and a receipt, not code Merlin can link. The runtime groups adjacent calls on one unit, writes a typed `func.call` for each group with paths to the binary and the receipt, checks every signature and binds the images. The functions are in [device_image.py](../../src/merlin/runtime/device_image.py), and [notebook 08](../../examples/tutorials/08-host-device-assembly.ipynb) walks through them.

Run `verify_image_graph` as well, because two images with identical signatures could otherwise trade places. Each value that enters a group from outside becomes one port of its image.

Next: [Configure the host code build](configure-the-host-code-build.md)
