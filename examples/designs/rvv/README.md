# RVV

Saturn, Kodiak and Iris share the RISC-V **vector instructions** in this design. Each system chooses the register width.

```text
rvv/spec/                  scalable instructions, arithmetic and an active register slice
└── saturn/spec/sys.py     reference instances
    ├── kodiak/spec/sys.py two compute cores with a matrix unit and a scalar core
    └── iris/spec/sys.py   two harts with a matrix unit and a vector-only hart
```

Each child names its parent in `PARENT`. The vector component keeps one implementation digest in all four systems, and only its modes change. See [describe a system](../../../docs/01-describe-a-design/describe-a-system.md).

| Declared in [`spec/`](spec/) | Left open |
|---|---|
| Setting the vector length: `VSETVLI`, `VSETIVLI`, `VSETVL` | The register width. Each system selects it |
| Integer arithmetic, saturating sums, reductions and widening | A nonzero restart index for arithmetic |
| Floating add, subtract and multiply with architectural exception flags | Physical flag reporting varies by implementation. See [Saturn](../saturn/README.md). |
| Packed, strided and ordered indexed loads and stores of 8 to 64 bits | Fault-only-first loads, unordered indexing and overlapping strided stores |

`config.py` declares `ScalableVector(registers=32)` and probes an active slice of eight 8-bit elements. A reserved encoding gives a compiler no permission to emit it.

Check one encoding against LLVM:

```sh
$ echo 'vadd.vv v3, v1, v2' | llvm-mc -triple=riscv64 -mattr=+v -show-encoding
	vadd.vv	v3, v1, v2                      # encoding: [0xd7,0x01,0x11,0x02]
```

The simulator sources the equations were read from are pinned in [`provenance/sources.json`](provenance/sources.json).
