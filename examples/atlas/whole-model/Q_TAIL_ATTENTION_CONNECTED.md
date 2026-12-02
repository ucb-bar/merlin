# Final expert queries feeding resident head-0 attention

The pinned SmolVLA expert layer-0 `q_proj` source has input `50×720`, weight
`960×720`, and no bias. `capture_q_projection_tail18.py` replays that pinned
source and verifies that `q_proj` followed by source RoPE at positions
113–162 reproduces all 50 captured head-0 Q rows. It saves rows **32–49**
and positions **145–162**, padding the 18 rows with 14 zero rows to the Atlas
M32 tile. All 720 reduction elements are used; 16 zero K lanes fill the 23rd
K32 panel. The source fixture is bound to the same full-head attention capture
as the existing first-query and attention models.

The capture uses the existing Atlas TorchAO pack and an independent E4M3FN
comparison. E8M0 codes are 122 for activation, 116 for weight, and 121 for
the Q consumed by attention. `build_q_projection_rope_tail18_virtual.py`
emits the registered Atlas virtual projection and BF16 RoPE program. Its
two output tiles land directly at the attention input addresses `0x84000`
and `0x84800`. Static input activations, weights, sine, and cosine are
staged once. No computed Q crosses a host boundary.

`profile_q_projection_tail_attention_connected.py` compiles this Q image
and the existing 163-key, 64-value-column attention image with the registered
19-pass `--atlas-compile` pipeline and its 64 KiB limit. It executes Q then
attention on the **same pinned npu_model Core**, resetting instruction state
between images while preserving VMEM. Keys, values, and the causal mask come
from the pinned full-head capture; they are staged before the first image.
The 18 real query rows use their exact source causal masks. The 14 padded
rows have zero Q and their outputs are discarded.

Two model runs with different initialization seeds match an independent
ordered MXU0/BF16 Q projection and RTL VPU RoPE oracle exactly, including
both pre-RoPE and post-RoPE tiles. BF16 multiply rounds to nearest; add and
subtract truncate high FP32 bits as in the selected RTL. The probability
FP8 bytes match an independent pack of the observed BF16 probabilities;
masked and padded key lanes are zero. Both PV output tiles match the
independent integer MXU1 oracle exactly. The complete 1 MiB VMEM state is
checked after **each** image and is identical in both seeded runs. The VMEM
oracle uses observed BF16 softmax P after checking pack, mask, and FP32
drift: an independent bit-exact RTL softmax oracle is still unavailable.

| Phase | Image | Cycles | Instructions | MXU0 busy | MXU1 busy | VPU busy |
|---|---:|---:|---:|---:|---:|---:|
| Q720 + RoPE145–162 | 4,744 B | 7,652 | 1,185 | 6,094 (79.64%) | 0 | 6,706 (87.64%) |
| Masked attention163 + PV64 | 2,088 B | 6,306 | 521 | 1,274 (20.20%) | 849 (13.46%) | 4,836 (76.69%) |

Neither image uses DMA or DRAM. Each is below the practical 64 KiB IMEM
budget, and resident VMEM stays within 1 MiB. Q differs from source FP32
by at most 0.15519. Attention P differs from independent quantized FP32
masked softmax by at most 0.01429, and the output by at most 0.00552;
output drift from unquantized source FP32 is at most 0.02580. These are
arithmetic diagnostics, not end-to-end model quality measurements.

The one-flag Merlin bringup mode now admits `smolvla-q-rope-tail18` from
its pinned fixture:

```sh
PYTHONPATH=src PATH="$ATLAS_BUILD/bin:$PATH" python -m merlin.compile_cli \
  --atlas-bringup-no-dram --workload smolvla-q-rope-tail18 \
  --output "$TASK_DIR/.tmp/q-tail-cli" --json
```

Its emitted SHA-256 exactly matches the image executed by the connected
model runner: `97861623e57a8fa902b53071819fe748317032e6215ae527c5579b97b2e99625`.
The attention image is compiled by the same registered pipeline from the
checked-in virtual source. The [source receipt](q_projection_tail18_source_receipt.json),
[connected receipt](q_projection_tail_attention_connected_receipt.json), and
[target](q_projection_tail_attention_connected_target.bin) pin the evidence.
No physical board was accessed.
