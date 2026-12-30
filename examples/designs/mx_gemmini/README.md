# MX-Gemmini design description

The [MX-Gemmini ISA](spec/isa.py) lists each command by family, and [isa_encoding.py](spec/isa_encoding.py) declares the mixed-precision layouts. Merlin loads the [design package](../../../docs/design-format.md) in `spec/` directly. The selected configuration is a 16-lane mesh with FP8 projections and the `tiny` decoder layer.

[`MxGemminiSoftware.traffic()`](spec/sw.py) connects commands to memory
ranges for trace analysis. Its [hardware assumptions](../../../docs/mx-controller-effects.md) cover
scale state, mode changes and loop expansion. Emission permissions remain in the ISA.

### Select the Rocket scalar VPU profile

```sh
merlin design export examples/designs/mx_gemmini/spec \
  --profile "$MX_VPU_PROFILE" \
  --out out/mx-vpu-design
python -m mx_gemmini_support.prep_oot --design out/mx-vpu-design \
  --vpu-profile "$MX_VPU_PROFILE" --resident-vpu --out out/mx-vpu-compiler
```

The optional view binds strict BF16 immediate add and multiply. The rounding
comes from [nums.py](spec/nums.py), and [sw.py](spec/sw.py) derives the selector values and
register ownership from the decoded cases in [isa.py](spec/isa.py). The current Rocket backend
uses eight lanes per row and two disjoint DMA-aligned scratchpad spans, with a
fence at completion. The loader checks the selected profile's VPU and storage
geometry. The row limit comes from the encoded row count, source and result
address widths, bank size, and the two physical spans. Profile and design
source digests are recorded next to the portable output. This adds scalar
capability to the existing compiler views. Packed-operation availability and
timing qualification remain profile-specific backend checks.

The selected catalog shares all 27 Gemmini mnemonics and their RoCC word selectors. Some shared commands have MX-specific register payloads, including the operand-format fields in `CONFIG.execute`. The 15 additional selectors cover scale memory, codebooks, mixed-K loop controls, queue status, BF16 vector execution, and scratchpad requantization. The authored ISA lists each command by family and the encoding file defines its bit layout.

```sh
merlin design inspect examples/designs/mx_gemmini/spec
python tests/integration/contracts/check_shared.py examples/designs/mx_gemmini/spec
```

[spec/isa.py](spec/isa.py) contains all 42 described instruction selectors and their RV64 RoCC register payloads. It preserves scale-memory, codebook, mixed-K and vector fields, including disabled or reserved forms. A successful encoding check describes bits, not availability or legal execution.

[spec/nums.py](spec/nums.py) records FP8 E4M3, FP6 E3M2 codebooks and FP4 E2M1 choices, 32-element E8M0 scale blocks, mixed lane precision, and BF16 tile accumulation. Packed FP4 values occupy four bits. FP6 operand bytes hold pairs of four-bit codebook indices, while each 16-entry, six-bit codebook occupies 12 bytes. Activations pack across logical rows and weights across logical columns. These choices are described separately from the selected FP8 profile.

[spec/sw.py](spec/sw.py) records the host geometry: 256 KiB of scratchpad and 64 KiB of accumulator allocation space. A scratchpad row is 16 bytes. The source's 512 accumulator rows and its tiling bound budget 64 BF16 results per allocation row, or 128 bytes. This is the host-visible capacity model, not a description of internal arithmetic or bank layout. The source host profile does not specify accumulator bank partitioning or a software-visible PE weight-slot count, so both remain explicit unknowns. The minimum tile-storage query excludes scale/codebook windows, additional resident buffers and a complete native-loop allocation.

The same software view declares the DIM=16 scale memory as a physical resource. `merlin design inspect examples/designs/mx_gemmini/spec --facts out/tools/circt/gemmini-mx` checks the exact `storage.ScalingFactorMem.subs` fact for eight banks of 128 × 16-byte rows, totaling 16 KiB. The native loop still owns scale-window allocation and arbitration. [Experiment preparation](../../tutorials/02-experiment-prep.ipynb)

The [CIRCT declaration](spec/config.py) selects the RoCC decoder and packed LUT write inputs. With fresh elaborated FIRRTL, run:

```sh
merlin circt extract --design examples/designs/mx_gemmini --fir path/to/MxGemminiRocketConfig.fir \
  --source-root "$CHIPYARD" --out out/tools/circt/gemmini-mx
```

[spec/app.py](spec/app.py) preserves six decoder-layer profiles, their stages and projection requirement, and the GPT-OSS routed-expert parameters. Kernel comparison requires the selected independent BF16 golden. Whole-model acceptance still requires checkpoint, corpus, token-policy and perplexity-bound choices.

`merlin oot new --design examples/designs/mx_gemmini/spec --levels auto --target mx_gemmini --flavor xdsl --input merlin.placed DIR` generates three virtual tiles alongside the machine dialect. Each covers one 32-element E8M0 scale block. The FP8 tile computes 16×16 BF16 using E4M3FN codes and scale bytes in the final activation column and weight row. The FP4 E2M1 and FP6 E3M2 LUT tiles compute 32×32 BF16. Each operand holds 512 data bytes followed by 32 scale bytes. FP6 adds 16 codebooks of 12 bytes per operand. Nibbles are paired along activation rows and weight columns.

The [numerical spec](spec/nums.py) distinguishes the virtual tile from a native projection.
A 32-row virtual activation fits 16 codebooks, one per row pair. It consumes 192 table bytes.
The native projection fits one activation table across the tensor and repeats it per 16 rows.
A 32-row activation needs 24 table bytes in that format. Native weight tables fit separately
per 16 columns. These layouts require separate encoding. Reinterpreting the index stream
with a different table changes values. The compiler chooses tiling and buffer reuse.

```sh
merlin design quant-formats examples/designs/mx_gemmini/spec
```

The two 16-lane reductions apply product truncation and per-lane rounding, scale each window's partial and accumulate the partials in BF16. Products larger than 448 saturate to 448 in every format. The reference requires finite operands and lane intermediates, combined scales in the normal exponent range, and normal-or-zero BF16 partials and outputs. The backend's `mx_gemmini_support.prep_oot` installs Rocket lowering. Direct FP6, additional scale codecs and an external multi-block accumulator seed have separate semantics. For Verilator checks of packed cases and FP8 weight reuse against independent host goldens, see [Notebook 02a](../../tutorials/02a-rtl-and-numerical-validation.ipynb) and [Notebook 02b](../../tutorials/02b-dispatch-and-native-validation.ipynb).

Source commits, file hashes and hardware/workload pins are retained in `provenance/sources.json`. The upstream notices are under `provenance/licenses/`.

## Expert kernels

The [source manifest](kernels/micro-mx.json) selects a Git revision, source files and build dependencies.
Set `MERLIN_CCA_MX_SOURCE` to an existing checkout for [Tutorial 07](../../tutorials/07-cca.ipynb).
Set `MERLIN_CCA_MX_ROCC_TESTS` to the pinned header repository in the manifest. The ladder generator imports its Python reference.
See [source verification](../../../docs/cca.md#the-design-boundary) for the inventory command.
