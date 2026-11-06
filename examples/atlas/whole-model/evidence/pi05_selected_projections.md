# π₀.₅ selected-scale expert projections

These are seven **independent** projections from one expert decoder layer. Each uses a
public checkpoint weight and a source PyTorch activation from a seeded input.
Packed E4M3 values use the application's selected E8M0 codes. The programs ran at
their complete source shapes on pinned `npu_model` with `numerics="rtl"` and
the VCS-calibrated `CurveMemoryBackend`. No full layer, host dispatch, RTL, or board
latency is measured here. Model output is not fed to the next projection.
Q also has an actual TorchAO capture whose packed bytes match the generated C
operand; the other six operands were packed directly with pinned RTL numerics.
K and V had one warmup before the two retained samples. The other five retained
a cold sample followed by a warm sample; their 27-cycle startup difference is
removed from the warm-cycle column.
The profiler checked output and surrounding memory guards. An independent
verifier checked receipt, operand and program hashes, full output metrics,
and five sampled cells against the pinned RTL FMA arithmetic mirror.
The device programs have not run in RTL simulation.

- npu_model revision: `47b8599d8ffbe5ddd96059ffe2b5be2427a410f5`
- DRAM timing curve SHA-256: `282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`
- [E8M0 selection](../pi05_expert_e8m0_scales.json) SHA-256: `4c0ff11a323cb78aec3a108a4436648b6d1a85169baceb874ebecb5c28660b27`
- Reproduce this table and figure from `examples/atlas/whole-model`:
  `python plot_selected_pi05_projections.py --evidence evidence --out evidence`.
  Input profile and operand manifests sit beside this report.

| Projection | M×N×K | A/W E8M0 | Launches | Warm cycles | Load/store MiB | MXU0 busy | MXU1 busy | VPU busy | DMA busy | Useful MXU0 peak | DRAM bound/cycles | Format error | Device error |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q | 50×2048×1024 | 121/117 | 1 | 7,421,518 | 8.00/0.25 | 8.89% | 0.00% | 0.00% | 86.66% | 1.380% | 78.92% | 0.66% | 3.86% |
| k | 50×256×1024 | 121/117 | 1 | 927,758 | 1.00/0.03 | 8.89% | 0.00% | 0.00% | 86.66% | 1.380% | 78.91% | 1.06% | 3.15% |
| v | 50×256×1024 | 121/117 | 1 | 927,758 | 1.00/0.03 | 8.89% | 0.00% | 0.00% | 86.66% | 1.380% | 78.91% | 0.55% | 3.81% |
| o | 50×1024×2048 | 121/117 | 1 | 7,327,566 | 8.00/0.12 | 9.03% | 0.00% | 0.00% | 86.54% | 1.397% | 78.72% | 3.67% | 5.83% |
| gate | 50×4096×1024 | 122/118 | 1 | 14,842,958 | 16.00/0.50 | 8.89% | 0.00% | 0.00% | 86.66% | 1.380% | 78.92% | 3.10% | 4.61% |
| up | 50×4096×1024 | 122/118 | 1 | 14,842,958 | 16.00/0.50 | 8.89% | 0.00% | 0.00% | 86.66% | 1.380% | 78.92% | 3.47% | 4.94% |
| down | 50×1024×4096 | 125/117 | 1 | 14,561,102 | 16.00/0.12 | 9.10% | 0.00% | 0.00% | 86.47% | 1.406% | 78.62% | 1.49% | 4.57% |

[Projection plot (PNG)](pi05_selected_projections.png) ·
[vector PDF](pi05_selected_projections.pdf) ·
[exact metrics CSV](pi05_selected_projections.csv)

`Busy` is the pinned model's execution-unit busy-cycle counter divided by total
measured device cycles. Units can work concurrently, so these percentages must not
be added. `Useful MXU0 peak` = `2MNK / (cycles × 2048 FLOP/cycle)`; it measures
end-to-end useful projection throughput relative to the configured MXU0 peak.
`DRAM bound/cycles` sums the peak-bandwidth lower bound for each launch:
`ceil((load beats + store beats - 1) / peak bandwidth)`, then divides by
measured cycles. It is not observed DRAM port occupancy. Load/store bytes
count physical DMA traffic, including tile
reloads. Errors are RMS relative to the source output RMS, not model quality.
The figure shows cycles, four separate execution-unit busy counters, and useful
MXU0 throughput. The CSV retains exact values and program hashes.

The next measurement gate is a composed attention/MLP layer with each device
output fed to the next operator, followed by host and RTL timing checks.
