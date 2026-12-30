# External references of the bundled designs

After this page you can give the optional **comparison tests** the outside sources they need, and say what each comparison covers.

Four bundled designs are compared with code Merlin did not write. Each test builds its reference from a local checkout at the revision pinned in the design's `provenance/sources.json`: [VTA](../../examples/designs/vta/provenance/sources.json), [Vortex](../../examples/designs/vortex/provenance/sources.json), [Muon](../../examples/designs/muon/provenance/sources.json) and [Radiance](../../examples/designs/radiance/provenance/sources.json).

## Supply the sources

```sh
export MERLIN_TEST_VTA_SRC="$vta"                 # tvm-vta
export MERLIN_TEST_AP_INCLUDE="$ap_types/include" # Xilinx arbitrary-precision types
export MERLIN_TEST_VORTEX_SRC="$vortex"
export MERLIN_TEST_CYCLOTRON_SRC="$cyclotron"
export MERLIN_TEST_RV32_SPIKE="$spike"            # a Spike binary with RV32 and commit logging
export MERLIN_TEST_LLD="$lld"                     # defaults to ld.lld
export MERLIN_TEST_CLUSTER_SRC="$radiance_mlir"
export MERLIN_TEST_ISSUER_SRC="$mx_gemmini_mlir"
python -m pytest -q -rs tests/integration/contracts/test_native_streams.py \
  tests/integration/contracts/test_native_alu.py \
  tests/integration/contracts/test_packet_execution.py \
  tests/integration/contracts/test_system_issuer.py \
  tests/unit/contracts/test_collective_handoffs.py
```

A test whose variable is missing is skipped, and `-rs` names it. The C++ reference needs `g++`, the two **RTL** comparisons `verilator` and `make`, the integer tests `rustc`, `llvm-mc` and the linker, and the issuer test `llvm-objcopy`.

## What each reference covers

| Reference | Test | Compared | Not covered |
|---|---|---|---|
| Xilinx HLS C++ of VTA | `test_native_streams.py::test_packet_reference` | Output bytes of product and ALU programs, with padding, repeated destinations and reset | Cycles and finite queues. A host adapter stands in for the FIFOs |
| LLVM and Spike | `test_native_alu.py::test_rv32_word_and_scalar_value` | 3,113 RV32 instruction words and their scalar results | Thread groups. Spike runs one thread |
| Vortex integer RTL | `test_native_alu.py::test_vortex_integer_rtl` | 104,529 results on active threads. Swapping two shift instructions must change 405 of them | Scheduling and register reads. Operands are injected into pinned decoder and result-selection fragments |
| Cyclotron, the Muon simulator | `test_wide_integer_model`, `test_wide_control_model`, `test_wide_branch_decisions` in `test_native_alu.py` | Integer results on one and on sixteen masked threads, split and join sequences, branch decisions | The whole simulator. A Rust adapter drives the pinned decoder, registers, ALU and mask updates |
| Vortex split and join RTL | `test_native_streams.py::test_warp_control` | Leader selection, split and predicate masks, deferred joins and restored masks | Execution on a full core |
| Archived Radiance command object | `test_system_issuer.py::test_gateway_object` | 35,528 instruction words, decoded into command groups and polling sequences | Register values, the paths taken and completion. The object is read, not run |
| Attention program in MLIR | `test_collective_handoffs.py` | The [handoffs](check-handoffs-across-control-flow.md) of a structural fixture against the simulator profile | Numerical equivalence and deployment |

The counts are the ones the tests assert. A pass says the design agrees with that reference on those inputs.

Next: [Check consecutive starts of a sequencer](check-consecutive-starts-of-a-sequencer.md)
