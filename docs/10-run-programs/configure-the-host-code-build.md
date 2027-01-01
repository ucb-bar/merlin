# Configure the host code build

An [OOT compiler](../07-out-of-tree-compilers/README.md) tells Merlin how to build **host code** for its platform in one file, `runtime/host.json`. After this page you can write that file and point Merlin at a toolchain of your own.

## Options

Merlin reads the file when a command takes `--repo "$OOT"`. Every key is optional, and an unknown key is an error. The fields and their defaults are in [host_phase.py](../../src/merlin/runtime/host_phase.py):

```python
optimize_host_ir: bool = True
contraction_lanes: int = 1
reuse_host_temporaries: bool = True
data_cache: DataCache | None = None
join_in_place: bool = False
```

`target_triple`, `compatible_triples` and `object_flags` select objects that link with the device code, and `expand_bf16` expands BF16 casts for a CPU without that format. `optimize_host_ir` switches the LLVM optimizer for host code. `contraction_lanes`, from 1 to 8, lets a host product work on several adjacent columns at once. `reuse_host_temporaries` shares scratch storage between values whose lifetimes do not overlap. `join_in_place` writes static slices straight into their final destination.

`data_cache` describes the data cache of the CPU so that Merlin can tile static permutations to fit it:

```json
{"object_flags": ["-mattr=+zba,+zbb,+zbs"],
 "data_cache": {"bytes": 32768, "line_bytes": 64}}
```

The first key is what the starter for the Gemmini example design writes. The cache sizes are an illustration, so use those of your CPU.

## Your own toolchain

Without a `toolchain` key Merlin uses its built-in RV64 runtime. A `toolchain` object replaces it and must name all eight of these:

```python
paths = ("cc", "objcopy", "bin_dir", "runtime_root", "linker_script")
lists = ("cflags", "includes", "startup")
```

Paths are relative to the repository, or to the checkout named by the environment variable in `checkout_env`.

A file with a toolchain must also set `target_triple` and three keys beside `toolchain`. `cycle_reader` names a C file that defines `static unsigned long cycle(void)`, the counter Merlin reads around a call. `link_inputs` and `device_link_inputs` list what to link into host and device code: a linker token as a string, a source file as `{"file": "helper.c"}`, relative to `runtime/`.

## Exponentials

The host compiler evaluates an FP32 exponential in FP64 and rounds the result back to FP32 ([host_math.py](../../src/merlin/runtime/host_math.py)). Evaluated in FP32, the result can fall on the other side of a halfway point and move a later **quantization** by one code.

## FP8 casts

LLVM has no FP8 type. The host compiler computes a cast from or to FP8 (E4M3) with FP32 and integer operations, and rounds once. The codes are those of PyTorch: a number that is too large for the format becomes NaN.

Next: [Generate a static C driver](generate-a-static-c-driver.md)
