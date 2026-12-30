# Bundled designs

Open a design’s name for a tour of the hardware, or go straight to its **`spec/`** directory to read the declarations.

## Accelerators

| Design | What to look for in the source |
| --- | --- |
| [Gemmini](gemmini/README.md) | [How a 16 × 16 array reuses weights across INT8 products](gemmini/spec/isa.py) |
| [MX-Gemmini](mx_gemmini/README.md) | [How FP8, FP6 and FP4 operands share block scales](mx_gemmini/spec/nums.py) |
| [Atlas](atlas/README.md) | [How a systolic array and an inner-product tree feed one vector unit](atlas/spec/sw.py) |
| [RVV](rvv/README.md) | [How vector length, masks and element widths affect each instruction](rvv/spec/isa.py) |
| [Vortex](vortex/README.md) | [How a warp splits and rejoins on an RV32 GPU core](vortex/spec/isa.py) |
| [Muon](muon/README.md) | [How threads select shared memory and synchronize across warps](muon/spec/isa.py) |
| [VTA](vta/README.md) | [How instruction packets reach the load, compute and store queues](vta/spec/isa.py) |

## Systems

These examples build on the accelerators above. Each `sys.py` shows what the system inherits and what changes.

| System | What it adds |
| --- | --- |
| [Saturn](saturn/README.md) | [Two choices of vector register width for RVV](saturn/spec/sys.py) |
| [Kodiak](kodiak/README.md) | [An outer-product unit on each of two Saturn cores](kodiak/spec/sys.py) |
| [Iris](iris/README.md) | [A matrix extension on two Saturn harts and a third hart for data movement](iris/spec/sys.py) |
| [Radiance](radiance/README.md) | [Two Muon cores that issue commands to a shared MX-Gemmini unit](radiance/spec/sys.py) |

To write your own design, start with [one transfer](../../docs/01-describe-a-design/example-design-with-one-transfer.md) or [one computation](../../docs/01-describe-a-design/example-design-with-one-computation.md). The [design guide](../../docs/01-describe-a-design/README.md) explains how the files fit together.
