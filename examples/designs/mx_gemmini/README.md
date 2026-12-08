# MX-Gemmini design description

The authored [MX-Gemmini ISA](spec/isa.py) uses SpecIR's `InstructionCatalog` and the mixed-precision layouts in [isa_encoding.py](spec/isa_encoding.py). Generate from these sources with the current SpecIR checkout, or read the [portable compiler views](../../../docs/design-format.md) in `spec/public/`. The selected configuration is a 16-lane mesh with FP8 projections and the `tiny` decoder layer.

The selected catalog shares all 27 Gemmini mnemonics and their RoCC word selectors. Some shared commands have MX-specific register payloads, including the operand-format fields in `CONFIG.execute`. The 15 additional selectors cover scale memory, codebooks, mixed-K loop controls, queue status, BF16 vector execution, and scratchpad requantization. The authored ISA lists each command by family and the encoding file defines its bit layout.

```sh
merlin design inspect examples/designs/mx_gemmini/spec
python tests/integration/contracts/check_shared.py examples/designs/mx_gemmini/spec
```

`spec/public/isa.py` contains all 42 described instruction selectors and their RV64 RoCC register payloads. It preserves scale-memory, codebook, mixed-K and vector fields, including disabled or reserved forms. A successful encoding check describes bits, not availability or legal execution. The optional `--specir` check in `check_shared.py` compares the same records with SpecIR's existing consumers.

`spec/public/nums.py` records FP8 E4M3, FP6 E3M2 codebooks and FP4 E2M1 choices, 32-element E8M0 scale blocks, mixed lane precision, and BF16 tile accumulation. Packed FP4 values occupy four bits. FP6 operand bytes hold pairs of four-bit codebook indices, while each 16-entry, six-bit codebook occupies 12 bytes. Activations pack across logical rows and weights across logical columns. These choices are described separately from the selected FP8 profile.

`spec/public/sw.py` records the host geometry: 256 KiB of scratchpad and 64 KiB of accumulator allocation space. A scratchpad row is 16 bytes. The source's 512 accumulator rows and its tiling bound budget 64 BF16 results per allocation row, or 128 bytes. This is the host-visible capacity model, not a description of internal arithmetic or bank layout. The source host profile does not specify accumulator bank partitioning or a software-visible PE weight-slot count, so both remain explicit unknowns. The minimum tile-storage query excludes scale/codebook windows, additional resident buffers and a complete native-loop allocation.

`spec/public/app.py` preserves six decoder-layer profiles, their stages and projection requirement, and the GPT-OSS routed-expert parameters. Kernel comparison requires the selected independent BF16 golden. Whole-model acceptance still requires checkpoint, corpus, token-policy and perplexity-bound choices.

MX floating-point arithmetic is not implemented by the public integer reference. Consequently, `merlin design generate ... --case query_projection` reports unsupported execution rather than substituting INT8 arithmetic. Native projection lowering, complete scheduling and hardware execution are separate backend work. The native description includes hardware-loop commands, but this addition does not implement a new compiler backend. Unlike Gemmini's, this `spec/public/isa.py` marks the loop instructions and their configuration commands `"compiler_use": {'policy': 'allowed', ...}`: a compiler for this design may emit them.

Source commits, file hashes and hardware/workload pins are retained in `provenance/sources.json`. The upstream notices are under `provenance/licenses/`. No private specIR implementation is included.
