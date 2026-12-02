# Measured Q·Kᵀ body shape sensitivity

The [meeting package](MEETING_BRIEF_2026-11-06.md) measures 18 selected
one-axis Q·Kᵀ score-matrix shapes around Gemma decode, π₀.₅ expert denoise,
and π₀.₅ vision anchors. All programs came from the checked
[`ablate_attention_shapes.py`](ablate_attention_shapes.py) compiler cases.
Their exact programs and synthetic admitted E4M3 inputs ran twice on pinned
`npu_model` `47b8599` with `numerics="rtl"` and the VCS-calibrated
`CurveMemoryBackend` curve SHA-256
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
Each pair produced the same model-cycle count and checked output bytes. The
seven streamed π₀.₅ expert shapes had one complete-shape warmup and also
passed the [independent receipt and staged-fixture verifier](evidence/attention-sweep-verification-v1.json).
The eleven nonstreamed Gemma and vision bodies passed the body profiler's
exact output and surrounding-memory checks; the verifier cross-checked their
program hashes and memory contracts. Staging a fixture is not an RTL run.

| Anchor and varied axis | Source M,N,K | Launches | Model cycles | Actual DMA load + store bytes |
| --- | --- | ---: | ---: | ---: |
| Gemma decode, anchor | `1,160,256` | 1 | 78,035 | Not recorded by nonstreamed profiler |
| Gemma M | `31,160,256`; `32,160,256`; `33,160,256` | 1 each | 78,035; 78,035; 156,067 | Not recorded |
| Gemma N | `1,159,256`; `1,161,256` | 1 each | 78,035; 93,631 | Not recorded |
| Gemma K | `1,160,255`; `1,160,257` | 1 each | 78,035; 86,866 | Not recorded |
| π₀.₅ expert, anchor | `50,1018,256` | 2 | 998,300 | 1,048,576 + 131,072 |
| π₀.₅ expert M | `49,1018,256`; `65,1018,256` | 2 each | 998,300; 1,497,430 | 1,048,576 + 131,072; 1,572,864 + 196,608 |
| π₀.₅ expert N | `50,1024,256`; `50,1025,256` | 2 each | 998,300; 1,060,688 | 1,048,576 + 131,072; 1,114,112 + 139,264 |
| π₀.₅ expert K | `50,1018,255`; `50,1018,257` | 2 each | 998,300; 1,111,334 | 1,048,576 + 131,072; 1,179,648 + 131,072 |
| π₀.₅ vision, anchor and K | `256,256,72`; `256,256,71`; `256,256,73` | 1 each | 433,311 each | Not recorded |

The Gemma M=32→33 boundary nearly doubles cycles, while its N=160→161
boundary adds 20.0%. For the π₀.₅ expert body, M=50→65 adds 50.0%,
N=1024→1025 adds 6.25%, and K=256→257 adds 11.3%. These changes track
different compiled tile counts or physical padding; they do not imply equal
useful work at the compared source shapes. The vision K=71,72,73 points
share program words and model cycles. Vision M/N variants are not yet
measured. The package's `measured_attention_score_sweep.csv` carries every
case, program and receipt SHA-256, launch count, model revision, and available
DMA and useful-MXU fractions.

These bodies omit query/key projections, RoPE, mask application, Gemma
soft-cap, softmax, the value product, output projection, host dispatch, and
source-layer quantization effects. No result here is a complete attention,
layer, model, RTL, or board latency.

## Reproduce

Generate the compiler cases with `ablate_attention_shapes.py`, then profile
each selected case in a fresh output path. Cases `000`–`007`, `021`, `026`,
and `027` use `atlas-mlir/tools/profile_looped_model.py`; cases `008`, `009`,
`013`, `017`–`020` use `profile_complete_projection.py` with
`--warmup 1 --repetitions 2`. The exact receipt names are in
[`verify_attention_sweep.py`](verify_attention_sweep.py). With the pinned
compiled cases, fixtures, and model source in the managed task, run:

```sh
../.tmp/venv/bin/python examples/atlas/whole-model/verify_attention_sweep.py \
  --evidence-root ../.tmp --out ../.tmp/new-attention-sweep-verification.json
```

The generated package embeds all 18 receipts and the verification report,
and reproduces its own 91 artifact hashes from those embedded inputs.
