# Integration tests

The tests in this folder need something a plain checkout lacks: a simulator, a
toolchain, a source checkout of a design, or a saved output. A test reads the location of
each input from a variable and skips, naming the variable, when it is unset.

- [Tests README](../README.md#inputs-that-are-not-distributed) lists the saved outputs that are not distributed.
- [External references of the bundled designs](../../docs/03-check-a-design-against-hardware/external-references-of-the-bundled-designs.md) and the other pages of [docs/03](../../docs/03-check-a-design-against-hardware/README.md) describe the source checkouts (`MERLIN_TEST_*_SRC` and similar).
- [`contracts/README.md`](contracts/README.md) says where the probes under `contracts/*_reference/` come from.
- [`.env.example`](../../.env.example) and each design's `.env.example` describe the simulators and the toolchain (`MERLIN_EXT_*`, `RISCV`). The tests read them through the same lookup.

Files here that do not start with `test_` are helpers or command-line scripts that a test or a docs page runs,
for example `designs/gemmini/replay_mixed.py` and `contracts/check_shared.py`. Those that take arguments print their usage with `--help`.

## A machine for the hardware suite

Configure the protected `hardware` environment and a trusted Linux runner labelled
`merlin-hardware`. The job expects Python with the project and frontend dependencies,
model2MLIR, Torch, the pinned MLIR and LLVM binaries, a C compiler and the Codex
sandbox on the runner. Keep credentials and external builds outside the checkout.

- Provide the extracted facts directories through `MERLIN_GEMMINI_FACTS`,
  `MERLIN_GEMMINI_MX_FACTS` and `MERLIN_ATLAS_FACTS`.
- For each design declaring image or profiled panels in its cycle model, point
  `MERLIN_<TARGET>_OOT_SOURCE` at a prepared compiler for the current design.
  Use the uppercase design name. The backend supplies build tools, quantization
  contracts and lowering. The test never writes into that compiler.
- For image panels provide `MERLIN_IMAGE_RUNNER`, `MERLIN_IMAGE_RUNNER_SHA256`
  and `MERLIN_IMAGE_CHECKER`. Keep the checker and its imports separate from the compiler.
  The runner must match the revision in the design's simulator declaration.
- For profiled panels configure the simulator checkouts in the design's
  `sims/cycle-approx.json`, the RISC-V compiler and any required reference archive
  (`MERLIN_PREP_MXQ` for mixed precision). Install the backend's Python bindings.
- Set `MERLIN_DEVICE_CI=1` for local execution. The
  [device test](oot/test_spec_device_execution.py) captures the declared
  projection from PyTorch, checks two shared-weight panels against CPU results,
  executes the compiler output and requires positive compute activity.
  Timings are simulator measurements. Each test checks one declared matrix workload.

## Variables

Paths in the last column are relative to this folder.

| Variable | Set it to | Tests |
| --- | --- | --- |
| `ATLAS_EMIT` | Path to the `atlas-emit` executable built from the atlas-mlir compiler. | `contracts/test_atlas_words.py`, `tools/cca/test_atlas_native.py`, `tools/cca/test_paired.py` |
| `ATLAS_HAND_REPO` | An atlas-mlir checkout. The tests load `test/test_dialect.py`, `test/test_mxu_numerics.py` and `docs/selected-variant-inventory.json` from it. | `contracts/test_atlas_words.py` |
| `ATLAS_OPT` | Path to the `atlas-opt` executable built from the atlas-mlir compiler. | `contracts/test_atlas_words.py`, `tools/cca/test_atlas_native.py` |
| `MACHINE_OPT` | Path to `machine-opt`, built from the dialect project Merlin generates for the Atlas design. | `contracts/test_atlas_words.py` |
| `TILE_OPT` | Path to `tile-opt`, built from the same generated project as `machine-opt`. | `contracts/test_atlas_words.py` |
| `MERLIN_ATLAS_CONNECTED` | Directory with `results.json` and `width-{64,288}-{mandatory,optimized}/`, each holding `compiled/` (`program.bin`, `atlas-machine.mlir`) and `run-0/`, `run-1/`. | `tools/cca/test_atlas_native.py`, `tools/cca/test_paired.py` |
| `MERLIN_ATLAS_FIR` | Elaborated FIRRTL file of the Atlas design (top module `AtlasCore`). | `tools/circt/test_designs.py` |
| `MERLIN_ATLAS_PROGRAMS` | Colon-separated directories of assembled Atlas programs, one `<name>.hex` file of instruction words per program. | `tools/cca/test_kernels.py` |
| `MERLIN_ATLAS_SOURCE` | Assembly source (`.S`) of the program in `MERLIN_ATLAS_WORDS`. | `tools/cca/test_kernels.py` |
| `MERLIN_ATLAS_SOURCES` | Optional. Colon-separated directories of `<name>.S` sources matching the files in `MERLIN_ATLAS_PROGRAMS`. | `tools/cca/test_kernels.py` |
| `MERLIN_ATLAS_SOURCE_ROOT` | The source checkout the Atlas FIRRTL was elaborated from. It resolves the source locations recorded in the FIRRTL. | `tools/circt/test_designs.py` |
| `MERLIN_ATLAS_VPU_SOURCE` | Assembly source (`.S`) of the program in `MERLIN_ATLAS_VPU_WORDS`. | `tools/cca/test_kernels.py` |
| `MERLIN_ATLAS_VPU_WORDS` | Hex word file of an Atlas program that reads both matrix-unit accumulators and subtracts them on the vector unit. | `tools/cca/test_kernels.py` |
| `MERLIN_ATLAS_WORDS` | Hex word file of the atlas-mlir example `test/examples/mxu0_k2`. | `tools/cca/test_kernels.py` |
| `MERLIN_CCA_ADVICE_ROOT` | Directory with `bank/catalog.json` and the saved grade verdicts (`verdict.json`) of a seed compiler and of the compiler written with CCA access, with the artifacts they reference. | `tools/cca/test_compiler_advice.py` |
| `MERLIN_CCA_BUDGET` | Optional. Largest number of scalar instructions CCA executes per program. | `tools/cca/test_kernels.py`, `tools/cca/test_spike_oracle.py` |
| `MERLIN_CCA_CONV_CATALOG` | Expert catalog JSON file that lists exactly one expert. | `tools/cca/test_paired.py` |
| `MERLIN_CCA_CONV_ROOT` | Directory with `control-tail/verdict.json` and `cca-tail/verdict.json`, the grade verdicts of a convolution compile before and after. | `tools/cca/test_paired.py` |
| `MERLIN_CCA_DENSE_PAIR` | Directory with the grades `wide/` and `retain/` (`grade.json`, `grade/candidate/000/`), `wide/lift`, `retain/rtl/elf-replay.json`, `catalog.json`, `broker.jsonl` and `compared/analysis.json`. | `tools/cca/test_qualification.py` |
| `MERLIN_CCA_GRAPH_ROOT` | Directory with `tinyllama-block-provenance/` (`decoder_layer0_mlp.mlir`, `commands/decoder_layer0_mlp/`) and `resnet-visible/` (`source.mlir`, `checked/`): placed MLIR and its compile output. | `tools/cca/test_graph.py` |
| `MERLIN_CCA_REGISTER_CASES` | Directory with `pinned-source/dual_mxu_pipeline_vpu.hex`, `final/odd-mreg.hex` and `final/receipt.json` (word digest and event count per case). | `tools/cca/test_shared_analysis.py` |
| `MERLIN_CCA_RESIDENCY_PAIR` | Directory with `reload/` and `resident/`, each holding an MX-Gemmini `pair.elf` and its Spike commit log `commit.log.gz`. | `tools/cca/test_shared_analysis.py` |
| `MERLIN_CIRCT_FACTS` | Directory with one `merlin circt extract` output directory per design. The test reads `gemmini/`. | `contracts/test_controller_dma.py` |
| `MERLIN_CIRCT_OPT` | Optional. Path to `circt-opt` when it is not on `PATH`. | `tools/circt/test_designs.py` |
| `MERLIN_DENSE_PANEL_BUNDLE` | The `bundle/` directory of a prepared dense panel (`bundle.json` inside, `package.json` beside it). | `oot/test_whole_program_live.py` |
| `MERLIN_DESIGN_SPEC` | Optional, generated replay suite only: the design specification whose digest `index.json` records. | `designs/gemmini/replay/historical/historical_replay_test.py` |
| `MERLIN_EXHAUSTIVE_READS` | Optional. Any value makes the read-port test sweep all 1,024 source-register pairs instead of five. | `contracts/test_native_command_probes.py` |
| `MERLIN_FIRTOOL` | Path to `firtool`. `test_designs.py` needs it only when `firtool` is not on `PATH`. | `tools/circt/test_controller_replay.py`, `tools/circt/test_designs.py` |
| `MERLIN_GEMMINI_DONOR_FACTS` | A `facts.json` that another introspection tool wrote for the same Gemmini build. The test compares it with `MERLIN_CIRCT_FACTS`. | `../unit/contracts/test_hardware_facts.py` |
| `MERLIN_GEMMINI_ELF` | The `matmul_ws-baremetal` ELF built from gemmini-rocc-tests. | `tools/cca/test_kernels.py` |
| `MERLIN_GEMMINI_FIR` | Elaborated FIRRTL file of the Gemmini design (top module `Gemmini`). | `tools/circt/test_designs.py`, `tools/circt/test_controller_replay.py` |
| `MERLIN_GEMMINI_MX_FIR` | Elaborated FIRRTL file of the MX-Gemmini design (top module `Gemmini`). | `tools/circt/test_designs.py` |
| `MERLIN_GEMMINI_MX_SOURCE_ROOT` | The source checkout the MX-Gemmini FIRRTL was elaborated from (the Chipyard tree). | `tools/circt/test_designs.py` |
| `MERLIN_GEMMINI_PROGRAMS` | The gemmini-rocc-tests `build/bareMetalC` directory. Every `*-baremetal` ELF in it becomes one test case. | `tools/cca/test_kernels.py`, `tools/cca/test_spike_oracle.py` |
| `MERLIN_GEMMINI_REPLAYS` | Output directory of [`replay_mixed.py`](designs/gemmini/replay_mixed.py), holding `rolling-command-replay/` and `oot-commands-integration/`. | `tools/cca/test_gemmini_mixed.py`, `tools/cca/test_paired.py` |
| `MERLIN_GEMMINI_SOURCE_ROOT` | The source checkout the Gemmini FIRRTL was elaborated from (the Chipyard tree). | `tools/circt/test_designs.py` |
| `MERLIN_LEAN` | Path to the `lean` executable. | `../unit/contracts/test_quant_proof.py` |
| `MERLIN_MX_CONNECTED` | Output directory of [`replay_connected.py`](designs/mx_gemmini/replay_connected.py): `narrow/`, `square/` and `profiles/`. | `tools/cca/test_mx_connected.py`, `tools/cca/test_paired.py` |
| `MERLIN_MX_PAIR` | Directory with the variants `reload/`, `resident/`, `unfenced/` and `wrong-row/` of one MX-Gemmini program. | `tools/cca/test_paired.py` |
| `MERLIN_PERFORMANCE_PANEL` | The `panel.json` of the same prepared dense panel. It must select the case `matmul:16x16x16`. | `oot/test_whole_program_live.py` |
| `MERLIN_RISCV64_UNKNOWN_ELF_GCC` | Path to `riscv64-unknown-elf-gcc`. `test_objects.py` needs it only when the compiler is not on `PATH`. | `tools/circt/test_controller_replay.py`, `tools/cca/test_objects.py` |
| `MERLIN_RUNTIME_ENGINE` | Optional. Engine name for the session tests (default `spike`). | `runtime/test_native_session_live.py` |
| `MERLIN_RUNTIME_SESSION_OOT` | A compiler repository for the Gemmini design that compiles the `tests/fixtures/frontend/session-int8` bundle. | `runtime/test_native_session_live.py` |
| `MERLIN_RUNTIME_TEST_HOST` | `1`, once the MLIR tools, Spike and the RISC-V toolchain are installed. | `runtime/test_bound_tile_oot.py`, `runtime/test_native_session_live.py` |
| `MERLIN_SPIKE` | Path to a `spike` built with the Gemmini extension. The `lib/` beside its `bin/` joins `LD_LIBRARY_PATH`. | `tools/cca/test_spike_oracle.py` |
| `MERLIN_SPIKE_TIMEOUT` | Optional. Seconds allowed per Spike run (default 900). | `tools/cca/test_spike_oracle.py` |
| `MERLIN_TEST_BUNDLES` | JSON file with a list of `{"bundle": <model bundle directory>, "baselines": {<program>: <prepared .mlir>}}`. `baselines` is optional. | `compiler/frontend/test_release_models.py` |
| `MERLIN_TEST_CONTROLLER_CORPUS` | Directory of `conv*.json` command lists whose digest `examples/designs/gemmini/provenance/sources.json` records as `corpus_sha256`. | `contracts/test_controller_service.py` |
| `MERLIN_TEST_DISPATCH_BUNDLE` | A model bundle directory (`bundle.json`) capturing one matrix product. The test also needs the RISC-V toolchain and a cycle-accurate Gemmini simulator. | `oot/test_dispatch_measurement.py` |
| `MERLIN_TEST_FPGA` | `1`. The test also needs `fpga-run-elf` on `PATH`, AWS credentials, `MERLIN_EXT_FIRESIM_RESULTS`, `MERLIN_EXT_GEMMINI_AGFI` and the RISC-V toolchain. One job holds the FPGA for minutes. | `oot/test_oot_firesim_live.py` |
| `MERLIN_TEST_GEMMINI_MODEL` | The libgemmini checkout pinned in `examples/designs/gemmini/provenance/sources.json`. | `contracts/test_native_extensions.py` |
| `MERLIN_TEST_HOST_PROBES` | Any value, once the RISC-V toolchain and the `spike` and `spike-mx` engines declared in `examples/designs/{gemmini,mx_gemmini}/sims` are installed. | `contracts/test_spec_interfaces.py` |
| `MERLIN_TEST_IRIS_FRAME` | The source checkout pinned as `iris-mlir-frames` in `examples/designs/iris/provenance/sources.json`. | `contracts/test_native_tiles.py` |
| `MERLIN_TEST_LOOP_DMA` | Directory of gemmini-rocc-tests bare-metal ELFs named `<program>-baremetal` (its `build/bareMetalC`). | `contracts/test_controller_dma.py` |
| `MERLIN_TEST_MATRIX_ROCKET` | The rocket-chip checkout pinned in `examples/designs/iris/provenance/sources.json`. | `contracts/test_matrix_words.py` |
| `MERLIN_TEST_MATRIX_SPIKE` | The riscv-isa-sim checkout pinned in `examples/designs/iris/provenance/sources.json`. | `contracts/test_matrix_words.py` |
| `MERLIN_TEST_MX_CHAIN` | A gemmini-rocc-tests checkout with the MX tests: `mx/templates/chain_vpu_spad_requant.c`, `mx/templates/fp8_dramloop_nc.c` and the `mx/` headers. | `contracts/test_resident_scales.py` |
| `MERLIN_TEST_MX_LOADS` | `1`, once the RISC-V toolchain and the `spike-mx` engine are installed. | `../unit/contracts/test_instruction_semantics.py` |
| `MERLIN_TEST_MX_MODEL` | The `software` directory of the MX-Gemmini checkout pinned in `examples/designs/mx_gemmini/provenance/sources.json`. | `contracts/test_native_conversion.py`, `contracts/test_native_extensions.py` |
| `MERLIN_TEST_NATIVE_PROBES` | Any value. The tests then require `MERLIN_IMAGE_RUNNER` and `MERLIN_IMAGE_RUNNER_SHA256`. | `contracts/test_native_command_probes.py` |
| `MERLIN_TEST_REQUANT_RTL` | Output directory of [`conversion_reference/emit.sh`](contracts/conversion_reference/README.md). | `contracts/test_native_conversion.py` |
| `MERLIN_TEST_TILE_CAPTURE` | Directory of captured bound tiles. Saved output, not distributed. | `contracts/test_native_frames.py` |
| `MERLIN_TEST_TILE_IMAGES` | Directory of the compiled device images of those tiles, with `verification.json`. Saved output, not distributed. | `contracts/test_native_frames.py` |
| `MERLIN_TEST_TILE_PACKAGE` | Optional. Directory with `spike/model.yaml` and the FireSim patch when they are not in `MERLIN_TEST_KODIAK_SRC`. | `contracts/test_matrix_kernel.py` |
| `MERLIN_TEST_VECTOR_SIM` | The RTL simulator executable of the Saturn design whose digest `examples/designs/saturn/provenance/sources.json` records as `witness_executable`. | `contracts/test_native_vectors.py` |
| `MERLIN_TEST_VECTOR_SPIKE` | A `spike` executable that runs `rv64gcv_zvl256b` programs. | `contracts/test_native_vectors.py` |
| `MERLIN_VERILATOR` | Path to the `verilator` executable. | `tools/circt/test_controller_replay.py` |
