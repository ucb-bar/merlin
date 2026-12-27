# MX-Gemmini controller effects

The command word gives the address fields. To recover the bytes a store touches, replay the active mode, slot and scale configuration. The equations live in [sw.py](../examples/designs/mx_gemmini/spec/sw.py). This guide explains their assumptions for the selected 16-lane build.

```text
CONFIG_CMD.execute ─────► operand modes ────┬──► matrix loop
                                            └──► store format
CONFIG_SCALE_MEM ───────► scale window ────────► scale writes
MX_LOAD_LUT / MX_LUT_DISABLE ──► live LUT flag ─► packing
```

## Which settings apply?

* A stride-only update leaves the last execution mode in effect. A queued format switch can pass independent loads carrying their own mode tags. The switch takes effect between the older loop's last compute and the next loop's first compute or D load.
* The controller orders host format and scale changes between older and younger stores. A host codebook load or disable changes the flag at dispatch. Loop-issued loads leave it unchanged. A footprint that cannot determine the flag must cover both possibilities or report an unknown.
* Matrix and convolution loops use two configuration slots each. A launch snapshots one slot. Its scale and codebook bases, mixed-K flags and K mask reset on reuse. A loop managing scales issues its own scale configuration before compute.
* Two loads into the same local rows can finish out of order. A consuming instruction or fence orders them. Host aliasing also requires a fence because the reservation station compares local addresses. Check platform visibility before reading results on the host.

## Read a footprint

| Transfer | Address or size rule |
| --- | --- |
| Scratchpad to host | `rows` requests of `columns` bytes at the configured byte stride |
| Accumulator to host | Each request writes a 64-byte BF16 beat or a 32-byte code beat. A narrow column count alone does not reduce it. |
| Paired rows | For `n` rows, count `ceil(n/2)` first beats. When enabled, the second beats start half a request pitch later and number `floor(n/2)`. |
| Requantized result | Include a separate E8M0 scale interval rounded up to 32-byte words. A masked final word can write fewer bytes. |
| Scratchpad requantization | `M × N / 32` scale bytes. An unaligned scale base leaves the bound unresolved. |

For example, three paired rows with a second beat enabled issue two first beats and one second beat. The odd tail has no partner. Inspect `_matrix_outputs` and `_output_beats` for the separate row, column and spatial tails.

The [configuration](../examples/designs/mx_gemmini/spec/config.py) distinguishes storage geometry from allocation. A 14-bit local row, garbage flag at bit 14 and accumulator flag at bit 31 describe a local address. In a packed preload, the low four destination bits select a column group. Physical scale storage has eight banks of 16-byte rows, totaling 16 KiB. The loop allocates scale and codebook windows per half. Bank geometry alone gives no arbitration or throughput guarantee.

## Check the limits

The selected build disables `MX_READ_SMEM` even though its [encoding](../examples/designs/mx_gemmini/spec/isa_encoding.py) exists. Check [availability](../examples/designs/mx_gemmini/spec/isa.py) before reasoning about a launch. Missing pitches, uncertain resident scale state, unsupported pooling and mixed-K modes can prevent a bounded footprint. Predicted issue counts do not measure completion cycles.

For [controller replay](design-format.md#qualify-instruction-effects), compare the observed command stream, decoded setup writes and predicted intervals. The [DMA tests](../tests/integration/contracts/test_controller_dma.py) check address coverage against ELF symbols. The [resident-scale tests](../tests/integration/contracts/test_resident_scales.py) check a separate numerical obligation.

<details>
<summary>RTL locations for the evaluated snapshot</summary>

The original analysis used Gemmini `6ef699ba`, master `27e74cd9`, MxGen `0fe52bc6` (PR 434), ordered store configurations (PR 435), Chipyard 1.14.0 and `MxGemminiRocketConfig` with two vector units. Re-extract facts for a different elaboration.

| Property | RTL source lines |
| --- | --- |
| DMA limit, accumulator type, memory geometry | `ConfigsMx.scala` 83, 96, 145 and `GemminiConfigs.scala` 84–87, 145–151 |
| Mode tagging, switch order, codebook flag | `Controller.scala` 306, 605–610, 1082–1196, 1277, 1807–1854 |
| Scale loads, slot reset and pair traversal | `LoopMatmul.scala` 542–550, 1300–1339, 1584–1715, 1800–1976, 2030–2097 |
| Store dependencies and packed columns | `ReservationStation.scala` 189–198, 336–339, 495–502 and `ExecuteController.scala` 809, 855, 887, 1292–1295 |
| Store beats and scale writes | `StoreController.scala` 85, 107–120, `Scratchpad.scala` 79–105, 538–556 and `MxRequantizer.scala` 498–510, 609–666 |
| Local address and convolution | `LocalAddr.scala` 21–31 and `LoopConv.scala` 891–894, 1251, 1299–1367 |

</details>
