# TorchAO one-Linear Atlas capture: exact compiler gap

The offline probe [`probe_torchao_linear_semantics.py`](probe_torchao_linear_semantics.py)
constructs one 32×32 bias-free `nn.Linear`, selects activation E8M0 code 122 and
weight code 116, and calls Model2MLIR `convert(...,
scheme="atlas_e8m0_fp8_linear", backend="fx_importer")`. The capture has 21
decomposed operations and no opaque operations. Its MLIR SHA-256 is
`b3c2a1fd3d8c5a5bc743697c6cd467400a3bc52b9b80ad5b434c608166393200`
with Model2MLIR `15e7c29ceb51e7bbea9cab4ae81b778828751388` and Merlin
`8ae924aa3397e3b66ec9423547cd49d20cc308aa` (before adding this probe).
Two consecutive captures gave that same hash.
The checked [JSON receipt](evidence/torchao-linear-semantic-gap-v1.json)
records the capture signatures, FP8 codes, compiler refusal, and arithmetic
counterexample.

Run in a Merlin worktree with Model2MLIR on `PYTHONPATH`:

```sh
PYTHONPATH=/path/to/model2mlir:src python \
  examples/atlas/whole-model/probe_torchao_linear_semantics.py \
  --receipt /path/to/task/.tmp/torchao_linear_semantics.json
```

The TorchAO FP8 bytes for the first three activation and weight values are
`38 18 18` hex. The probe checks those bytes against Merlin's `rtl_fp8pack_codes`
at both selected E8M0 codes. The captured activation path is F32 → BF16 → F32
→ multiply by 32 → clamp to ±448 → FP8 → three zero/flush selects → F32 ×
1/32. The weight is an immutable FP8 input extended to F32 and multiplied by
1/2048. The sole `linalg.matmul` has F32 operands, multiplication, addition,
and output. Module provenance records the quantization scheme and code pair;
the FP8 cast operation does not carry Merlin's required per-operation policy,
input domain, or scale-code attributes.

`translate_linalg_text` refuses at that cast with:

```text
BF16-to-FP8 truncation needs policy, domain, and scale code
```

That refusal is correct. `recognize_bf16_fp8_truncation` admits only a declared
BF16 → E4M3 cast, optionally with BF16 inverse-scale multiplication. The
captured cast is F32 → E4M3 after a longer clamp/flush chain. Assigning the
missing attributes to that cast would misstate its source type and erase the
checks that implement TorchAO's FP8 conversion.

There is also a real arithmetic difference after packing. The fixture uses
dequantized first-lane values `[1, 1/16, 1/16]` in both operands, scaled by
the chosen E8M0 codes. TorchAO's F32 matmul returns
`1.537799835205078e-05` (exactly `129/8388608`). For Atlas's ordered BF16
accumulation, each of the two `1/256` products is halfway between BF16 values
at the running sum of 1 and rounds to even back to 1. The corresponding
analytic ordered-BF16 result after the same combined power-of-two scale is
`1.52587890625e-05` (`1/65536`). This is a counterexample to an
equivalence rewrite from the captured F32 matmul to MXU0. The probe does not
execute `npu_model`, QEMU, Spike, or a physical board; the BF16 result is an
analytic reference, not a measured model output.

## Minimum safe bridge

1. In Model2MLIR, mark each selected `AtlasE8M0Linear` as an explicit **target
   precision change**, with its activation/weight code pair, finite source
   domain, immutable FP8 weight bytes, and selected MXU accumulator/output
   policy. A module-level provenance string alone cannot establish these
   facts for an arbitrary cast or multiple Linear sites.
2. Recognize the *entire* activation pack chain, including BF16 rounding,
   power-of-two scale, clamp, both flushes, and positive-zero
   canonicalization. Prove it matches RTL FP8Pack on the declared domain and
   preserve the source-to-pack use edge. Lower it to a VMEM-resident Atlas
   runtime pack. Do not admit a bare F32 → FP8 truncation as `pack_fp8`.
3. Recognize the FP8 weight boundary and the dequantize → transpose → F32
   matmul chain as one selected Linear site. Rewrite the contraction only
   under the explicit MXU precision-change policy, with expected outputs
   computed by the selected `npu_model` RTL numerics. Treat the F32 result as
   source-reference data; it is not the target expected output.
4. Keep intermediate tensors in Atlas VMEM and prove a full dataflow path from
   pack through MXU to the device-resident consumer. Use no DRAM or DMA.

The [one-site selected-precision gate32 bridge](TORCHAO_GATE32_SELECTED_VMEM.md)
implements those steps for one pinned source panel using a reviewed VMEM
machine template. General TorchAO Linalg lowering remains open.
