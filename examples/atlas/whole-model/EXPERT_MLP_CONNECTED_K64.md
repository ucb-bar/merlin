# Connected pretrained SmolVLA expert K64 phase proof

Three resident virtual programs extend the [K32 milestone](EXPERT_MLP_CONNECTED_K32.md)
to two **distinct** expert output-channel tiles and one ordered K64 down
reduction. Merlin's virtual sources compile through registered Atlas-MLIR
`--atlas-compile` at clean source revision
`f367521fbd453377510240633efd30fd20d3f2a9`. The source checkpoint is
`lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205`.
The generic Merlin `--atlas-bringup-no-dram` CLI separately compiled the
second-channel and K64-reduction virtual sources to the exact same binary
hashes as direct registered pipeline invocation; its two receipts are under
`evidence/`. The phase ABI receipt binds the source fixtures and virtual
source hashes, while the model receipt binds all three machine images.

1. The first program computes gate/up channels 0–31 over K720, on-device
   SiLU×up, and a K32 down partial.
2. While the core is halted and drained, the model host writes only the
   second channel tile's immutable gate/up FP8 weight slots and down panel-1
   weight slot. The second program computes gate/up channels 32–63 over
   K720 and stores its on-device SiLU×up tile in a distinct VMEM slot.
3. The model host replaces two now-dead gate weight slots with immutable
   down weights for panels 0 and 1. The 268-byte third program restores
   both **device-produced** SiLU×up tiles from VMEM, packs them to FP8,
   and uses MXU0 reset then accumulate for all 64 ordered K terms. It
   writes the scaled BF16 down K64 output to VMEM.

The same `npu_model` core executes all phases. Its instruction fetch is
reloaded at each halted boundary; **VMEM is never reset or used as a host
input to the next program**. Diagnostic model reads check the result but do
not feed numerical values into later phases. Before each relaunch, the model checks that host writes changed
only the documented immutable FP8 slots. After each program, it compares
every byte of the full 1 MiB VMEM against an independent ordered RTL
oracle, including all live intermediate tiles, weights, guards, and
untouched bytes. Two runs with different randomized register seeds pass.
This qualifies program reload and memory preservation in the selected
model. The physical USB/JTAG transport for paused weight and IMEM uploads
has not been qualified; these are model cycles and exclude upload time.

| Phase | IMEM | Cycles | Retired instructions | Immutable weight upload |
|---|---:|---:|---:|---:|
| First channels | 4,708 B | 7,633 | 1,176 | initial staging |
| Second channels | 4,712 B | 7,633 | 1,177 | 48,128 B |
| Ordered down K64 | 268 B | 613 | 66 | 2,048 B |

The three programs total **15,879 device cycles**, excluding uploads and
program reload time. Useful final-output work is 3,014,656 MACs, or
189.85 useful MACs per device cycle. Aggregate complete-phase MXU0 and
VPU busy duties are 80.28% and 88.70%. The first two producer programs
also compute K32 down partials that the final ordered K64 reduction does
not use; those redundant 65,536 MACs are excluded from useful work.
Engine busy includes packing, weight movement, and readout, so it is not
matrix arithmetic occupancy.

Both model runs match the independently derived down K64 physical BF16
output SHA256 `2e40c6a50226f1f372461e20a9227ae19229ef4255426a0cc9120be2eb613dfe`.
No program contains DMA, and no DMA engine busy cycles occur. The highest
admitted VMEM address is **652,288 bytes exclusive**, within 1 MiB; all
three images fit 64 KiB IMEM. The stage and model receipts under
`evidence/smolvla-expert-connected-k64-*.json` pin each source tile,
compiled image, compiler/model revision, every phase VMEM digest, C00/C01
deltas, engine counters, and exact upload byte counts.

The pretrained second gate tile is the already committed N64 gate
fixture. The second up tile was captured from the pinned checkpoint's
BF16 `up_proj.weight` rows 32–63. Its local cache link was broken, so
only those 46,080 bytes and the safetensors header were fetched by HTTP
byte range. The file revision and linked ETag identify the checkpoint;
the complete 906 MB file was **not** rehashed locally. As a cross-check,
the immediately preceding rows 0–31 from the same ranged file repack
byte for byte to the existing committed TorchAO up fixture. The second
tile uses the same Atlas BF16-first E4M3/TorchAO pack and E8M0 code 116;
all FP8 bytes satisfy the selected MXU0 finite-normal domain. The
capture script, compact fixture, raw range digest, and packed-byte hash
are committed with this proof.

This is a connected **M32/N32/K64 partial down output**, not a full
expert MLP. Full K2048 requires 64 such gate/up channel tiles and an
ordered 64-panel down reduction. The demonstrated phase protocol permits
temporal immutable weight replacement while retaining the numerical
intermediates in VMEM, but a full-layer memory schedule and upload cost
still need qualification.
