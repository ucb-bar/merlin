# MX-Gemmini design description

The [MX-Gemmini ISA](spec/isa.py) lists each command by family, and [isa_encoding.py](spec/isa_encoding.py) declares the mixed-precision layouts. Merlin loads the [design package](../../../docs/design-format.md) in `spec/` directly. The hardware is a 16-lane mesh that multiplies FP8, FP6 and FP4 operands. A program chooses among them: `FORMATS` at the top of [app.py](spec/app.py) sets the default format, `mxfp8`, and the layers that use another one. `MODEL` selects the `tiny` decoder layer. Changing either leaves the hardware description and its tile mappings unchanged.

[isa_operations.py](spec/isa_operations.py) lists the state that commands leave behind (the CSRs), and each operation of the mesh, the vector unit, the requantizer and the memory paths, with the data formats of its operands and the CSR values that select them. A switch from FP8 to FP4 is therefore a `CONFIG` that writes `formats.a_format` and `formats.b_format`, and it has to come before the first product that reads them.

### Select the Rocket scalar VPU profile

```sh
merlin design export examples/designs/mx_gemmini/spec \
  --profile "$MX_VPU_PROFILE" \
  --out out/mx-vpu-design
python -m mx_gemmini_support.prep_oot --design out/mx-vpu-design \
  --vpu-profile "$MX_VPU_PROFILE" --resident-vpu --out out/mx-vpu-compiler
```

The optional view binds strict BF16 immediate add and multiply. The rounding
comes from [nums.py](spec/nums.py), and [sw.py](spec/sw.py) uses the selector
order in [isa_encoding.py](spec/isa_encoding.py). The current Rocket backend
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

[spec/nums.py](spec/nums.py) records FP8 E4M3, FP6 E3M2 codebooks and FP4 E2M1 choices, 32-element E8M0 scale blocks, mixed lane precision, and BF16 tile accumulation. Packed FP4 values occupy four bits. FP6 operand bytes hold pairs of four-bit codebook indices, while each 16-entry, six-bit codebook occupies 12 bytes. Activations pack across logical rows and weights across logical columns. `operand_pairs` in [config.py](spec/config.py) lists the activation and weight formats a processing element multiplies together: any two of FP8 and direct FP6, or both operands in FP4, or both in FP6 with codebooks.

[spec/sw.py](spec/sw.py) records the host geometry: 256 KiB of scratchpad and 64 KiB of accumulator allocation space. A scratchpad row is 16 bytes. The source's 512 accumulator rows and its tiling bound budget 64 BF16 results per allocation row, or 128 bytes. This is the host-visible capacity model, not a description of internal arithmetic or bank layout. The source host profile does not specify accumulator bank partitioning or a software-visible PE weight-slot count, so both remain explicit unknowns. The minimum tile-storage query excludes scale/codebook windows, additional resident buffers and a complete native-loop allocation.

The same software view declares the DIM=16 scale memory as a physical resource. `merlin design inspect examples/designs/mx_gemmini/spec --facts out/tools/circt/gemmini-mx` checks the exact `storage.ScalingFactorMem.subs` fact for eight banks of 128 × 16-byte rows, totaling 16 KiB. The native loop still owns scale-window allocation and arbitration. [Experiment preparation](../../tutorials/02-experiment-prep.ipynb)

The [CIRCT declaration](circt.json) selects the RoCC decoder and packed LUT write inputs. With fresh elaborated FIRRTL, run:

```sh
merlin circt extract --design examples/designs/mx_gemmini --fir path/to/MxGemminiRocketConfig.fir \
  --source-root "$CHIPYARD" --out out/tools/circt/gemmini-mx
```

[spec/app.py](spec/app.py) preserves six decoder-layer profiles, their stages and projection requirement, and the GPT-OSS routed-expert parameters. Kernel comparison requires the selected independent BF16 golden. Whole-model acceptance still requires checkpoint, corpus, token-policy and perplexity-bound choices.

`merlin oot new --design examples/designs/mx_gemmini/spec --levels auto --target mx_gemmini --flavor xdsl --input merlin.placed DIR` generates five virtual tiles alongside the machine dialect. Each covers one 32-element E8M0 scale block. The FP8 tiles compute 16×16 (`projection`) and 32×32 (`matmul_fp8`) BF16 using E4M3FN codes and scale bytes in the final activation column and weight row. `matmul_fp8_unscaled` is the 32×32 tile for plain E4M3FN matrices: every scale is 1, so the operands hold none, and the lowering supplies the constant scales that the loop reads. The FP4 E2M1 and FP6 E3M2 LUT tiles compute 32×32 BF16. Each operand holds 512 data bytes followed by 32 scale bytes. FP6 adds 16 codebooks of 12 bytes per operand. Nibbles are paired along activation rows and weight columns.

The two 16-lane reductions apply product truncation and per-lane rounding, scale each window's partial and accumulate the partials in BF16. Products larger than 448 saturate to 448 in every format. The reference requires finite operands and lane intermediates, combined scales in the normal exponent range, and normal-or-zero BF16 partials and outputs. The backend's `mx_gemmini_support.prep_oot` installs Rocket lowering. Direct FP6, additional scale codecs and an external multi-block accumulator seed have separate semantics. For Verilator checks of packed cases and FP8 weight reuse against independent host goldens, see [Notebook 02a](../../tutorials/02a-rtl-and-numerical-validation.ipynb) and [Notebook 02b](../../tutorials/02b-dispatch-and-native-validation.ipynb).

Source commits, file hashes and hardware/workload pins are retained in `provenance/sources.json`. The upstream notices are under `provenance/licenses/`.
