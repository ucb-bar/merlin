# Controller assumptions

Controller state and DMA boundaries absent from the instruction layouts.

Gemmini 6ef699ba, master 27e74cd9 with MxGen 0fe52bc6 (PR 434) and store configs kept in program order
(PR 435) (chipyard 1.14.0 classes, MxGemminiRocketConfig = MxRocket(mx.mxDefault), with two vector
units). Command names, operand bit slices and their source lines come from `merlin circt extract` facts
of that elaboration. The host register width, the RoCC custom-3 opcode, the registers each command reads
and writes, and the payload fields come from spec/isa.py, joined by encoding. MX_READ_SMEM (funct 28) is
described but marked disabled: no module of this elaboration decodes it, and no gemmini source of this
revision names it. Declared here: the RTL ports the register values arrive on, the roles, the calls to
skip or stop at, the host memory each command writes and each hardware loop reads, and the hardware
loops. Constants of the elaboration not in the spec: dma_maxbytes 64 (ConfigsMx.scala:83), 40-bit loop
addresses (operand facts io_cmd_bits_rs1/rs2 [39:0]), 8-byte accumulator entries (accType MxFloat(8,8,4)
padded to 64 bits, ConfigsMx.scala:96, Arithmetic.scala:23; config.ACCUMULATOR_ROW_BYTES / DIM). Mode: a
command carries the operand formats of the last CONFIG_EX that is not strides-only (front mode tagger,
Controller.scala:1082-1118; config_banks keeps it as CONFIG_CMD.execute.strides_only0); an operand is
quad unless its format and alt are 0 or it is direct FP6 (format 1 without uselut), and LUT tags never
apply on this E3M2 lane (e4m3QuadThroughput is false, Controller.scala:605-610). The footprints use the
output format and the CONFIG_SCALE_MEM state last issued before the store. The store path reads both from
the execute controller when the data passes, and this build applies a config that a store reads after the
older stores and before the younger ones (mx_ordered_store_configs, on in this build,
GemminiConfigs.scala:87; Controller.scala:1120-1196; ReservationStation.scala:189-198, 495-502;
ExecuteController.scala:809, 887). A loop that manages its scales issues its own CONFIG_SCALE_MEM ahead
of its computes, which sets the scale base to 0 and the bounds to the loop's. The codebook flag is
outside that order: a host MX_LOAD_LUT or MX_LUT_DISABLE changes it when it is dispatched
(Controller.scala:1807-1814, 1849-1854), a load that a loop issues leaves it alone, and stores and
SPAD_REQUANT read it live (Controller.scala:306, 1277). No footprint assumes its value. With
overlap_mx_format_switch, on in this build (GemminiConfigs.scala:84), LoopMatmul parks a CONFIG_EX that
arrives while loops run (one that keeps BF16 output or repeats the last one; any other waits in the
command queue until no loop is being unrolled, Controller.scala:1164-1174) and emits it after their last
compute and before the first compute or D load of any later loop (LoopMatmul.scala:1419-1420, 1800-1841,
2030-2032); what passes it (loads, load and store configs, and later loops' configuration and their A, B,
scale and codebook loads) carries its own mode tag, so program order still decides each command's mode.
memory_writes: an MVOUT from the scratchpad writes rows x columns bytes, store-form CONFIG byte_stride
apart (DMA.scala:607). From the accumulator the columns never set the byte count: every row request
writes a 64-byte BF16 beat, or a 32-byte beat of requantized codes (Scratchpad.scala:96-100, 538-556).
StoreController.scala:107-120 pairs rows (rows/2 requests, twice the stride apart) unless the store's
activation is quad or a loop store is neither shared nor single-weight; WriteReqExpander
(Scratchpad.scala:79-105) writes a second beat half the request pitch further when the store is quad or
shared and has 16 columns and its output is BF16 or 8-bit codes (a 4-bit code row shares the first beat's
address, Scratchpad.scala:81-82; E4M3 output counts as 8-bit, though after a host MX_LOAD_LUT left the
LUT flag on it is 4-bit: an over-approximation), but not for the odd last row of a paired store. A
requantized accumulator store (any output format but 3, ExecuteController.scala:855) also Puts E8M0
scales at its CONFIG_SCALE_MEM base plus an offset inside its [GN][M] walk (MxRequantizer.scala:498-510,
609-666); the footprint bounds them by the larger of the 4-bit and 8-bit walks, and a word the stores
leave partly filled is written with a byte mask (MxRequantizer.scala:624-637). STORE_SPAD_CMD writes host
memory only through those scale Puts. SPAD_REQUANT Puts M*N/32 scale bytes in 32-byte words at scale_dram
(SpadRequant.scala:29-38,108; MxRequantizer.scala:650); an unaligned base is unbounded. A 1-D store
(store-form pool_size != 0, StoreController.scala:85) is not modelled. LOOP_WS and LOOP_CONV_WS are
hardware loops, two configuration slots each like plain Gemmini. LoopMatmul.scala (lines 1584-1715) also
takes LOOP_WS_CONFIG_SCALES, _SCALE_STRIDES, _LUTS, _KMIX, _KMASK and _KMIX_A into the slot; a retiring
loop clears the scale and codebook bases, the mixed-K flags and the K mask (LoopMatmulState.reset,
LoopMatmul.scala:1300-1339), so those return to 0 after every launch (resets). Each launch with a scale
base issues MX_LOAD_SCALES for its B scales and, unless its A is resident (A = 0) and its slot still
holds the same A-scale slice, its A scales (LoopMatmul.scala:1898-1948), K/2 rows of (I or J tiles,
doubled for a quad operand) x DIM bytes, a scale stride apart, and a CONFIG_SCALE_MEM ahead of its
computes that sets the scale base to 0 (LoopMatmul.scala:542-550); with codebook bases it issues
MX_LOAD_LUT for them (LoopMatmul.scala:1950-1976), 16 entries of 6 bits (FP6) or 8 bits per codebook,
(I*DIM << quad act) >> G activation and max((J*DIM << quad weight) >> G, 1) weight codebooks (times K/2
per K block), G the live LUT granularity. A single-activation loop stores row-tile pairs and a single-
weight loop column-tile pairs (st_ipair_r, st_pair_r, LoopMatmul.scala:2075-2097; the MX store unit
always runs multi-element, lines 681-749): BF16 tile (i, j) at C + 64*(i*c_stride + j) bytes (c_stride
BF16 elements per row), a requantized one at C + i*quad_nd*DIM + 2*j, full_c at C + 2*DIM*i*c_stride +
128*j, each MVOUT 2*DIM (paired) or DIM rows less the last tile's 5-bit row pad, and 16 columns less the
4-bit column pad (and DIM/2 for an odd column-pair count) on the last. Loads follow plain Gemmini with
4-tile operand blocks (DIM bytes per tile row) and single 8-byte-entry accumulator blocks
(LoopMatmul.scala:13-355); mixed-K loops (KMIX, KMIX_A), residual add, layernorm/softmax (no normalizer
in this build) and launches with zero bounds are not modelled. LOOP_CONV_WS is LoopConv.scala unchanged
but for the command mode (line 1251); this build forces off pooling, the training transposes and input
dilation (has_max_pool and has_training_convs false, LoopConv.scala:1299-1367), and its MVOUTs are plain
accumulator stores at ((b*out_rows + orow)*out_cols + ocol)*out_stride + och bytes
(LoopConv.scala:891-894). unrolls_to counts the primitive commands each launch issues. Local addresses:
every MVIN, MVOUT, PRELOAD, COMPUTE and STORE_SPAD local operand is a LocalAddr (LocalAddr.scala:21-31):
<p>_row the 14 bits of 4 x 4096 scratchpad or 2 x 256 accumulator rows (ConfigsMx.scala:145,
GemminiConfigs.scala:145-151), <p>_garbage bit 14 and <p>_is_accumulator bit 31; the scratchpad joins its
4 ScratchpadBank arrays, the accumulator (whose partition the spec leaves open) the 2 arrays of
AsymmetricTwoPortSyncMem, each 1024-bit row word held by 2 slices side by side (SyncMem.scala:55-82).
Under the packed MX accumulator layout the low 4 bits of a PRELOAD destination pick a column group, not a
row (ExecuteController.scala:1292-1295, ReservationStation.scala:336-339); the row named is still that
address.
