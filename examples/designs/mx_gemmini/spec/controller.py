"""Controller state and DMA boundaries absent from the instruction layouts.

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
"""


def _block_storage():
    """Direct tiled launches with paired code and scale banks."""
    def operation(action, requires=None, **fields):
        return {"action": action, "fields": fields, "requires": requires or {}}

    execute = {"execute." + key: [0] for key in (
        "strides_only", "lut", "alt_format", "weight_alt_xor", "a_format",
        "b_format", "transpose_a", "transpose_b", "activation")}
    execute.update({"execute." + key: [1] for key in ("ws", "a_stride", "c_stride")})
    config = operation("configuration")
    return {
        "accumulator_group": 2, "accumulator_bits": 64, "dma_alignment": 32,
        "format": "fp8.e4m3.raw", "encoding": "E4M3", "scale_encoding": "E8M0", "config_code": 0,
        "outputs": {"0": "tiled E4M3", "3": "BF16"},
        "left_base": "A_spad", "right_end": "B_spad_end", "product_stage": "PRELOAD_CMD",
        "unused_addresses": ["A_lut", "B_lut", "A_scale", "B_scale"],
        "commands": {
            "CONFIG_CMD": {"forms": {"load": config, "store": config,
                "execute": operation("configure", execute, output="execute.out_format")}},
            "CONFIG_SCALE_MEM": operation("select", {"managed": [0], "act_in_place": [0]},
                i="i", j="j", k="k", left="act_half", right="weight_half", resident="resident"),
            "LOOP_WS_CONFIG_SPAD_AB": config, "LOOP_WS_CONFIG_BOUNDS": config,
            "FLUSH_CMD": operation("reset"),
            "LOAD_CMD": operation("codes", base="destination_row"),
            "MX_LOAD_SCALES": operation("scales", gated="gated", destination="destination",
                                        width="row_bytes", select="select"),
            "STORE_CMD": operation("readout", width="source_columns", base="source_row", rows="source_rows"),
            "LOOP_WS": operation("product", {"skip_stages": [7], "spad_only": [1], "transpose_a": [0],
                "transpose_b": [0], "activation": [0], "full_c": [0], "resadd": [0]},
                destination="c_spad_row", advance="inc_acc_address", accumulate="accumulate", tiled="reuse_tiled"),
            "VPU_EXEC": operation("pointwise", {"op": [3, 4], "broadcast": [0]}, op="op", immediate="immediate"),
            "SPAD_REQUANT": operation("requantize", tiled="tiled", m="m", n="n", resident="resident"),
        },
    }


def _loop_ws():
    return {'source': 'LoopMatmul.scala (gemmini 6ef699ba)',
     'configured_by': ['LOOP_WS_CONFIG_BOUNDS', 'LOOP_WS_CONFIG_ADDRS_AB', 'LOOP_WS_CONFIG_ADDRS_DC',
                       'LOOP_WS_CONFIG_STRIDES_AB', 'LOOP_WS_CONFIG_STRIDES_DC', 'LOOP_WS_CONFIG_SPAD_AB',
                       'LOOP_WS_CONFIG_SCALES', 'LOOP_WS_CONFIG_SCALE_STRIDES', 'LOOP_WS_CONFIG_LUTS',
                       'LOOP_WS_CONFIG_KMIX', 'LOOP_WS_CONFIG_KMASK', 'LOOP_WS_CONFIG_KMIX_A'],
     'slots': 2,
     'resets': {'LOOP_WS_CONFIG_SCALES': 0,
                'LOOP_WS_CONFIG_SCALES.a': 0,
                'LOOP_WS_CONFIG_SCALES.b': 0,
                'LOOP_WS_CONFIG_LUTS': 0,
                'LOOP_WS_CONFIG_LUTS.a': 0,
                'LOOP_WS_CONFIG_LUTS.b': 0,
                'LOOP_WS_CONFIG_KMIX': 0,
                'LOOP_WS_CONFIG_KMIX.alt': 0,
                'LOOP_WS_CONFIG_KMIX.direct_fp6': 0,
                'LOOP_WS_CONFIG_KMIX_A': 0,
                'LOOP_WS_CONFIG_KMIX_A.alt': 0,
                'LOOP_WS_CONFIG_KMIX_A.direct_fp6': 0,
                'LOOP_WS_CONFIG_KMASK': 0,
                'LOOP_WS_CONFIG_KMASK.low64': 0,
                'LOOP_WS_CONFIG_KMASK.high64': 0},
     'values': {'DIM': 'sw.mesh_dim',
                'T': 'max(sw.scale_block // DIM, 1)',
                'dma_bytes': '64',
                'addr_bits': '40',
                'acc_bytes': 'config.ACCUMULATOR_ROW_BYTES // DIM',
                'I': 'LOOP_WS_CONFIG_BOUNDS.i',
                'J': 'LOOP_WS_CONFIG_BOUNDS.j',
                'K': 'LOOP_WS_CONFIG_BOUNDS.k',
                'pad_I': 'LOOP_WS_CONFIG_BOUNDS.pad_i % DIM',
                'pad_J': 'LOOP_WS_CONFIG_BOUNDS.pad_j % DIM',
                'pad_K': 'LOOP_WS_CONFIG_BOUNDS.pad_k % DIM',
                'A': 'LOOP_WS_CONFIG_ADDRS_AB.a',
                'A_spad': 'LOOP_WS_CONFIG_SPAD_AB.a',
                'B_spad_end': 'LOOP_WS_CONFIG_SPAD_AB.b',
                'B': 'LOOP_WS_CONFIG_ADDRS_AB.b',
                'D': 'LOOP_WS_CONFIG_ADDRS_DC.d',
                'C': 'LOOP_WS_CONFIG_ADDRS_DC.c',
                'A_stride': 'LOOP_WS_CONFIG_STRIDES_AB.a_stride',
                'B_stride': 'LOOP_WS_CONFIG_STRIDES_AB.b_stride',
                'D_stride': 'LOOP_WS_CONFIG_STRIDES_DC.d_stride',
                'C_stride': 'LOOP_WS_CONFIG_STRIDES_DC.c_stride',
                'A_scale': 'LOOP_WS_CONFIG_SCALES.a',
                'B_scale': 'LOOP_WS_CONFIG_SCALES.b',
                'A_scale_stride': 'LOOP_WS_CONFIG_SCALE_STRIDES.a_stride',
                'B_scale_stride': 'LOOP_WS_CONFIG_SCALE_STRIDES.b_stride',
                'A_lut': 'LOOP_WS_CONFIG_LUTS.a',
                'B_lut': 'LOOP_WS_CONFIG_LUTS.b',
                'kmix': 'LOOP_WS_CONFIG_KMIX',
                'akmix': 'LOOP_WS_CONFIG_KMIX_A',
                'skip_A': 'bits(skip_stages, 0, 1)',
                'skip_B': 'bits(skip_stages, 1, 1)',
                'skip_D': 'bits(skip_stages, 2, 1)',
                'skip_ex': 'bits(skip_stages, 3, 1)',
                'skip_store': 'bits(skip_stages, 4, 1)',
                'fmt_a': 'CONFIG_CMD.execute.strides_only0.a_format',
                'fmt_w': 'CONFIG_CMD.execute.strides_only0.b_format',
                'alt': 'CONFIG_CMD.execute.strides_only0.alt_format',
                'uselut': 'CONFIG_CMD.execute.strides_only0.lut',
                'alt_w': '(CONFIG_CMD.execute.strides_only0.alt_format + '
                         'CONFIG_CMD.execute.strides_only0.weight_alt_xor) % 2',
                'out_format': 'CONFIG_CMD.execute.strides_only0.out_format',
                'act_quad': '(fmt_a != 0 or alt) and not (fmt_a == 1 and not uselut)',
                'weight_quad': '(fmt_w != 0 or alt_w) and not (fmt_w == 1 and not uselut)',
                'bf16': 'out_format == 3',
                'beat': '(1 + bf16) * sw.mesh_dim * bytes.bf16',
                'apart': 'bf16 or (out_format == 0 and not alt) or (out_format == 1 and not uselut)',
                'S': 'CONFIG_CMD.store.byte_stride',
                'narrow_act': 'act_quad or A_lut != 0',
                'narrow_type': 'weight_quad or B_lut != 0',
                'shared': 'not narrow_act and not narrow_type',
                'ipair': 'not narrow_act',
                'pair': 'not narrow_type',
                'iter_I': 'ipair * ((I + 1) // 2) + (1 - ipair) * I',
                'iter_J': 'pair * ((J + 1) // 2) + (1 - pair) * J',
                'st_pad_I': '(LOOP_WS_CONFIG_BOUNDS.pad_i + ipair * (I % 2) * DIM) % (2 * DIM)',
                'pair_pad': 'pair * (J % 2) * DIM // 2',
                'rows_full': '(1 + ipair) * DIM',
                'rows_last': 'rows_full - st_pad_I',
                'last_col_full': 'pad_J + pair_pad == 0',
                'quad_nd': 'pair * J + (1 - pair) * 2 * J',
                'C_row_tile': 'full_c * 2 * DIM * C_stride + (1 - full_c) * (bf16 * 4 * DIM * C_stride + (1 - '
                              'bf16) * quad_nd * DIM)',
                'C_col_tile': 'full_c * DIM * DIM // 2 + (1 - full_c) * (bf16 * 4 * DIM + (1 - bf16) * DIM // 8)',
                'tag_paired': '(weight_quad and not act_quad) or shared',
                'tag_split': 'act_quad or weight_quad or shared',
                'P': '(1 + tag_paired) * S',
                'layernorm': 'activation == 2 or activation == 4',
                'block_len': 'max(dma_bytes // (DIM * bytes.operand), 1)',
                'block_len_acc': 'max(dma_bytes // (DIM * acc_bytes), 1)',
                'A_blocks': 'min(transpose_a * I + (1 - transpose_a) * K, block_len)',
                'B_blocks': 'min(transpose_b * K + (1 - transpose_b) * J, block_len)',
                'D_blocks': 'min(J, low_d * block_len + (1 - low_d) * block_len_acc)',
                'loads_A': 'A != 0 and not skip_A',
                'loads_B': 'B != 0 and not skip_B',
                'loads_D': 'D != 0 and not skip_D',
                'executes': 'not skip_ex',
                'scale_managed': 'A_scale != 0',
                'A_scales_loaded': 'scale_managed and (A != 0 or None)',
                'stores_C': 'C != 0 and not skip_store and not spad_only',
                'stores_spad': 'not skip_store and spad_only',
                'byte_codes': '(out_format == 1 and not uselut) or (out_format == 0 and not alt and None)',
                'tsplit': 'reuse_tiled and stores_spad and ipair and byte_codes',
                'G': 'bits(CONFIG_SCALE_MEM.lut_log2_rows, 0, 5)',
                'lut_bits_a': '6 * (fmt_a == 1 and uselut) + 8 * (1 - (fmt_a == 1 and uselut))',
                'lut_bits_b': '6 * (fmt_w == 1 and uselut) + 8 * (1 - (fmt_w == 1 and uselut))',
                'act_books': '((I * DIM) << narrow_act) >> G',
                'weight_books': 'max(((J * DIM) << narrow_type) >> G, 1) * (lut_per_k_block * (K // T) + (1 - '
                                'lut_per_k_block))',
                'scale_rows': 'max(bits(K // T, 0, 8), 1)',
                'A_scale_row': '((I << narrow_act) * DIM) // 8 * 8',
                'B_scale_row': '((J << narrow_type) * DIM) // 8 * 8',
                'scale_base': '(1 - (scale_managed and executes)) * CONFIG_SCALE_MEM.dram',
                'scale_tiles_i': '(scale_managed and executes) * bits(I, 0, 9) + (1 - (scale_managed and '
                                 'executes)) * CONFIG_SCALE_MEM.i',
                'scale_tiles_j': '(scale_managed and executes) * bits(J, 0, 9) + (1 - (scale_managed and '
                                 'executes)) * CONFIG_SCALE_MEM.j',
                'walk_rows': '(1 - act_quad) * ((scale_tiles_i + 1) // 2) + act_quad * scale_tiles_i',
                'walk_bytes': 'max(scale_tiles_j * (1 + weight_quad) * sw.mesh_dim // sw.scale_block * walk_rows '
                              '* 2 * sw.mesh_dim, scale_tiles_j // 2 * scale_tiles_i * sw.mesh_dim)'},
     'shape': ['I', 'J', 'K', 'pad_I', 'pad_J', 'pad_K'],
     'addresses': ['A_spad', 'B_spad_end', 'A', 'B', 'C', 'D', 'A_scale', 'B_scale', 'A_lut', 'B_lut'],
     'strides': ['A_stride', 'B_stride', 'C_stride', 'D_stride', 'A_scale_stride', 'B_scale_stride'],
     'unrolls_when': 'I > 0 and J > 0 and K > 0 and not resadd and not kmix and not akmix and not layernorm',
     'unrolls_to': {'MX_LOAD_SCALES': 'A_scales_loaded + scale_managed',
                    'MX_LOAD_LUT': '(A_lut != 0) + (B_lut != 0)',
                    'LOAD_CMD': 'loads_A * (transpose_a * (((I) + (A_blocks) - 1) // (A_blocks)) * K + (1 - '
                                'transpose_a) * I * (((K) + (A_blocks) - 1) // (A_blocks)))',
                    'LOAD2_CMD': 'loads_B * (transpose_b * J * (((K) + (B_blocks) - 1) // (B_blocks)) + (1 - '
                                 'transpose_b) * (((J) + (B_blocks) - 1) // (B_blocks)) * K)',
                    'LOAD3_CMD': 'loads_D * I * (((J) + (D_blocks) - 1) // (D_blocks))',
                    'CONFIG_SCALE_MEM': 'executes * scale_managed',
                    'PRELOAD_CMD': 'executes * I * J * K',
                    'COMPUTE_AND_FLIP_CMD': 'executes * J * K',
                    'COMPUTE_AND_STAY_CMD': 'executes * (I - 1) * J * K',
                    'STORE_CMD': 'stores_C * iter_I * iter_J',
                    'STORE_SPAD_CMD': 'stores_spad * iter_J * (iter_I + tsplit * (iter_I - 1 + (st_pad_I < '
                                      'DIM)))'},
     'overwrites': {'CONFIG_SCALE_MEM': 'executes and scale_managed', 'CONFIG_CMD.norm': 'stores_C and layernorm'}}


def _loop_conv_ws():
    return {'source': 'LoopConv.scala (gemmini 6ef699ba)',
     'configured_by': ['LOOP_CONV_WS_CONFIG_1', 'LOOP_CONV_WS_CONFIG_2', 'LOOP_CONV_WS_CONFIG_3',
                       'LOOP_CONV_WS_CONFIG_4', 'LOOP_CONV_WS_CONFIG_5', 'LOOP_CONV_WS_CONFIG_6'],
     'slots': 2,
     'values': {'DIM': 'sw.mesh_dim',
                'dma_bytes': '64',
                'addr_bits': '40',
                'acc_bytes': 'config.ACCUMULATOR_ROW_BYTES // DIM',
                'batch_size': 'LOOP_CONV_WS_CONFIG_1.batch',
                'in_rows': 'LOOP_CONV_WS_CONFIG_1.input_rows',
                'in_channels': 'LOOP_CONV_WS_CONFIG_1.input_channels',
                'out_channels': 'LOOP_CONV_WS_CONFIG_1.output_channels',
                'out_rows': 'LOOP_CONV_WS_CONFIG_1.output_rows',
                'out_cols': 'LOOP_CONV_WS_CONFIG_1.output_columns',
                'stride': 'LOOP_CONV_WS_CONFIG_1.stride',
                'padding': 'LOOP_CONV_WS_CONFIG_1.padding',
                'kernel_dim': 'LOOP_CONV_WS_CONFIG_2.kernel_size',
                'pochs': 'LOOP_CONV_WS_CONFIG_2.channels',
                'batches': 'LOOP_CONV_WS_CONFIG_2.batches',
                'lpad': 'LOOP_CONV_WS_CONFIG_3.left_pad',
                'kchs': 'LOOP_CONV_WS_CONFIG_3.kernel_channels',
                'kcols': 'LOOP_CONV_WS_CONFIG_3.kernel_cols',
                'krows': 'LOOP_CONV_WS_CONFIG_3.kernel_rows',
                'in_cols': 'LOOP_CONV_WS_CONFIG_3.input_cols',
                'dpad': 'LOOP_CONV_WS_CONFIG_3.down_pad',
                'upad': 'LOOP_CONV_WS_CONFIG_3.up_pad',
                'rpad': 'LOOP_CONV_WS_CONFIG_3.right_pad',
                'orows': 'LOOP_CONV_WS_CONFIG_4.output_rows',
                'ocols': 'LOOP_CONV_WS_CONFIG_4.output_cols',
                'out_stride': 'LOOP_CONV_WS_CONFIG_4.output_stride',
                'weight_stride': 'LOOP_CONV_WS_CONFIG_4.weight_stride',
                'in_stride': 'LOOP_CONV_WS_CONFIG_4.input_stride',
                'weights': 'LOOP_CONV_WS_CONFIG_5.weights',
                'output': 'LOOP_CONV_WS_CONFIG_5.output',
                'bias': 'LOOP_CONV_WS_CONFIG_6.bias',
                'input': 'LOOP_CONV_WS_CONFIG_6.input',
                'kernel_dilation': 'LOOP_CONV_WS_CONFIG_4.kernel_dilation',
                'fmt_a': 'CONFIG_CMD.execute.strides_only0.a_format',
                'fmt_w': 'CONFIG_CMD.execute.strides_only0.b_format',
                'alt': 'CONFIG_CMD.execute.strides_only0.alt_format',
                'uselut': 'CONFIG_CMD.execute.strides_only0.lut',
                'alt_w': '(CONFIG_CMD.execute.strides_only0.alt_format + '
                         'CONFIG_CMD.execute.strides_only0.weight_alt_xor) % 2',
                'out_format': 'CONFIG_CMD.execute.strides_only0.out_format',
                'act_quad': '(fmt_a != 0 or alt) and not (fmt_a == 1 and not uselut)',
                'weight_quad': '(fmt_w != 0 or alt_w) and not (fmt_w == 1 and not uselut)',
                'bf16': 'out_format == 3',
                'beat': '(1 + bf16) * sw.mesh_dim * bytes.bf16',
                'apart': 'bf16 or (out_format == 0 and not alt) or (out_format == 1 and not uselut)',
                'S': 'CONFIG_CMD.store.byte_stride',
                'scale_base': 'CONFIG_SCALE_MEM.dram',
                'scale_tiles_i': 'CONFIG_SCALE_MEM.i',
                'scale_tiles_j': 'CONFIG_SCALE_MEM.j',
                'walk_rows': '(1 - act_quad) * ((scale_tiles_i + 1) // 2) + act_quad * scale_tiles_i',
                'walk_bytes': 'max(scale_tiles_j * (1 + weight_quad) * sw.mesh_dim // sw.scale_block * walk_rows '
                              '* 2 * sw.mesh_dim, scale_tiles_j // 2 * scale_tiles_i * sw.mesh_dim)',
                'paired': 'not act_quad',
                'P': '(1 + paired) * S',
                'irows_unpadded': 'orows * stride + krows + (kernel_dilation - 1) * (krows - 1) - 1 - upad - dpad',
                'icols_unpadded': 'ocols * stride + kcols + (kernel_dilation - 1) * (kcols - 1) - 1 - lpad - rpad',
                'block_len': 'max(dma_bytes // (DIM * bytes.operand), 1)',
                'block_len_acc': 'max(dma_bytes // (DIM * acc_bytes), 1)',
                'pixels_per_row_eff': 'max(pixels_per_row, 1)',
                'bias_och_step': 'min(pochs, block_len_acc * DIM)',
                'weight_och_step': 'min(pochs, block_len * DIM)',
                'weight_loads': '(((pochs) + (weight_och_step) - 1) // (weight_och_step)) * krows * kcols * '
                                '(((kchs) + (DIM) - 1) // (DIM))',
                'new_weights': '(((pochs) + (DIM) - 1) // (DIM)) * krows * (((kcols) + (pixels_per_row_eff) - 1) '
                               '// (pixels_per_row_eff)) * (((kchs) + (DIM) - 1) // (DIM))',
                'matmuls': 'new_weights * batches * orows * (((ocols) + (DIM) - 1) // (DIM))',
                'last_pixels': 'ocols % DIM'},
     'shape': ['batch_size', 'in_rows', 'in_cols', 'in_channels', 'out_rows', 'out_cols', 'out_channels',
               'kernel_dim', 'stride', 'padding', 'batches', 'orows', 'ocols', 'pochs', 'krows', 'kcols', 'kchs'],
     'addresses': ['input', 'weights', 'bias', 'output'],
     'strides': ['in_stride', 'weight_stride', 'out_stride'],
     'unrolls_when': 'batches > 0 and orows > 0 and ocols > 0 and pochs > 0 and krows > 0 and kcols > 0 and kchs '
                     '> 0',
     'unrolls_to': {'LOAD2_CMD': '(weights != 0) * weight_loads',
                    'LOAD3_CMD': '(bias != 0) * batches * orows * (((ocols) + (DIM) - 1) // (DIM)) * (((pochs) + '
                                 '(bias_och_step) - 1) // (bias_och_step))',
                    'PRELOAD_CMD': 'matmuls',
                    'COMPUTE_AND_FLIP_CMD': 'new_weights',
                    'COMPUTE_AND_STAY_CMD': 'matmuls - new_weights',
                    'STORE_CMD': '(output != 0) * batches * orows * (((ocols) + (DIM) - 1) // (DIM)) * (((pochs) '
                                 '+ (DIM) - 1) // (DIM))',
                    'CONFIG_CMD': '(bias != 0) + (input != 0) + (weights != 0)'},
     'overwrites': {'CONFIG_CMD.load': 'bias != 0 or input != 0 or weights != 0'}}


def command_binding():
    binding = {'schema': 'merlin.command_binding',
     'spec': {'path': '.', 'host_registers': 'host_gpr'},
     'machine': {'object_base': 2147483648, 'pc_unit': 'byte', 'delay_slots': 0, 'extensions': 'imafdc'},
     'commands': {'catalog': 'command.io_cmd_bits_inst_funct', 'field': [25, 7]},
     'sources': {'rs1': 'io_cmd_bits_rs1', 'rs2': 'io_cmd_bits_rs2'},
     'roles': {'load': ['LOAD_CMD', 'LOAD2_CMD', 'LOAD3_CMD', 'MX_LOAD_SCALES', 'MX_LOAD_LUT'],
               'store': ['STORE_CMD'],
               'move': ['PRELOAD_CMD', 'STORE_SPAD_CMD'],
               'compute': ['COMPUTE_AND_FLIP_CMD', 'COMPUTE_AND_STAY_CMD', 'LOOP_WS', 'LOOP_CONV_WS', 'VPU_EXEC',
                           'SPAD_REQUANT'],
               'config': ['CONFIG_CMD', 'CONFIG_SCALE_MEM', 'MX_SCALE_FMT', 'MX_LUT_DISABLE',
                          'LOOP_WS_CONFIG_BOUNDS', 'LOOP_WS_CONFIG_ADDRS_AB', 'LOOP_WS_CONFIG_ADDRS_DC',
                          'LOOP_WS_CONFIG_STRIDES_AB', 'LOOP_WS_CONFIG_STRIDES_DC', 'LOOP_WS_CONFIG_SPAD_AB',
                          'LOOP_WS_CONFIG_SPAD_C', 'LOOP_WS_CONFIG_SCALES', 'LOOP_WS_CONFIG_SCALE_STRIDES',
                          'LOOP_WS_CONFIG_LUTS', 'LOOP_WS_CONFIG_KMIX', 'LOOP_WS_CONFIG_KMASK',
                          'LOOP_WS_CONFIG_KMIX_A', 'LOOP_CONV_WS_CONFIG_1', 'LOOP_CONV_WS_CONFIG_2',
                          'LOOP_CONV_WS_CONFIG_3', 'LOOP_CONV_WS_CONFIG_4', 'LOOP_CONV_WS_CONFIG_5',
                          'LOOP_CONV_WS_CONFIG_6'],
               'sync': ['QUEUE_FREE'],
               'control': ['FLUSH_CMD', 'CLKGATE_EN', 'COUNTER_OP']},
     'skip_calls': ['printf', 'putchar', 'printMatrix', 'printhex', 'printstr', 'sprintf', 'vprintfmt'],
     'stop_calls': ['exit', 'abort', 'tohost_exit'],
     'memory_writes': {'STORE_CMD': {'requires': 'CONFIG_CMD.store.pool_size == 0',
                                     'values': {'from_acc': 'source_is_accumulator',
                                                'n': 'source_rows',
                                                'c': 'source_columns',
                                                'fmt_a': 'CONFIG_CMD.execute.strides_only0.a_format',
                                                'fmt_w': 'CONFIG_CMD.execute.strides_only0.b_format',
                                                'alt': 'CONFIG_CMD.execute.strides_only0.alt_format',
                                                'uselut': 'CONFIG_CMD.execute.strides_only0.lut',
                                                'alt_w': '(CONFIG_CMD.execute.strides_only0.alt_format + '
                                                         'CONFIG_CMD.execute.strides_only0.weight_alt_xor) % 2',
                                                'out_format': 'CONFIG_CMD.execute.strides_only0.out_format',
                                                'act_quad': '(fmt_a != 0 or alt) and not (fmt_a == 1 and not '
                                                            'uselut)',
                                                'weight_quad': '(fmt_w != 0 or alt_w) and not (fmt_w == 1 and not '
                                                               'uselut)',
                                                'bf16': 'out_format == 3',
                                                'beat': '(1 + bf16) * sw.mesh_dim * bytes.bf16',
                                                'apart': 'bf16 or (out_format == 0 and not alt) or (out_format == '
                                                         '1 and not uselut)',
                                                'S': 'CONFIG_CMD.store.byte_stride',
                                                'scale_base': 'CONFIG_SCALE_MEM.dram',
                                                'scale_tiles_i': 'CONFIG_SCALE_MEM.i',
                                                'scale_tiles_j': 'CONFIG_SCALE_MEM.j',
                                                'walk_rows': '(1 - act_quad) * ((scale_tiles_i + 1) // 2) + '
                                                             'act_quad * scale_tiles_i',
                                                'walk_bytes': 'max(scale_tiles_j * (1 + weight_quad) * '
                                                              'sw.mesh_dim // sw.scale_block * walk_rows * 2 * '
                                                              'sw.mesh_dim, scale_tiles_j // 2 * scale_tiles_i * '
                                                              'sw.mesh_dim)',
                                                'paired': 'not act_quad',
                                                'P': '(1 + paired) * S'},
                                     'regions': [{'name': 'scratchpad rows',
                                                  'when': 'not from_acc',
                                                  'requires': 'c <= 64',
                                                  'address': 'host_address',
                                                  'rows': 'n',
                                                  'row_stride': 'S',
                                                  'row_bytes': 'c'},
                                                 {'name': 'accumulator rows',
                                                  'when': 'from_acc',
                                                  'requires': 'c >= 1 and c <= sw.mesh_dim',
                                                  'address': 'host_address',
                                                  'rows': 'paired * ((n + 1) // 2) + (1 - paired) * n',
                                                  'row_stride': 'P',
                                                  'row_bytes': 'beat'},
                                                 {'name': 'accumulator rows, second beats',
                                                  'when': 'from_acc and c == sw.mesh_dim and apart',
                                                  'address': 'host_address + P // 2',
                                                  'rows': 'paired * (n // 2) + (1 - paired) * n',
                                                  'row_stride': 'P',
                                                  'row_bytes': 'beat'},
                                                 {'name': 'requantizer scales',
                                                  'when': 'from_acc and not bf16',
                                                  'address': 'scale_base',
                                                  'row_bytes': '(walk_bytes + 31) // 32 * 32'}]},
                       'STORE_SPAD_CMD': {'values': {'from_acc': 'source_is_accumulator',
                                                     'fmt_a': 'CONFIG_CMD.execute.strides_only0.a_format',
                                                     'fmt_w': 'CONFIG_CMD.execute.strides_only0.b_format',
                                                     'alt': 'CONFIG_CMD.execute.strides_only0.alt_format',
                                                     'uselut': 'CONFIG_CMD.execute.strides_only0.lut',
                                                     'alt_w': '(CONFIG_CMD.execute.strides_only0.alt_format + '
                                                              'CONFIG_CMD.execute.strides_only0.weight_alt_xor) % '
                                                              '2',
                                                     'out_format': 'CONFIG_CMD.execute.strides_only0.out_format',
                                                     'act_quad': '(fmt_a != 0 or alt) and not (fmt_a == 1 and not '
                                                                 'uselut)',
                                                     'weight_quad': '(fmt_w != 0 or alt_w) and not (fmt_w == 1 '
                                                                    'and not uselut)',
                                                     'bf16': 'out_format == 3',
                                                     'beat': '(1 + bf16) * sw.mesh_dim * bytes.bf16',
                                                     'S': 'CONFIG_CMD.store.byte_stride',
                                                     'scale_base': 'CONFIG_SCALE_MEM.dram',
                                                     'scale_tiles_i': 'CONFIG_SCALE_MEM.i',
                                                     'scale_tiles_j': 'CONFIG_SCALE_MEM.j',
                                                     'walk_rows': '(1 - act_quad) * ((scale_tiles_i + 1) // 2) + '
                                                                  'act_quad * scale_tiles_i',
                                                     'walk_bytes': 'max(scale_tiles_j * (1 + weight_quad) * '
                                                                   'sw.mesh_dim // sw.scale_block * walk_rows * 2 '
                                                                   '* sw.mesh_dim, scale_tiles_j // 2 * '
                                                                   'scale_tiles_i * sw.mesh_dim)'},
                                          'regions': [{'name': 'requantizer scales',
                                                       'when': 'from_acc and not bf16',
                                                       'address': 'scale_base',
                                                       'row_bytes': '(walk_bytes + 31) // 32 * 32'}]},
                       'SPAD_REQUANT': {'when': 'm != 0 and n >= sw.scale_block',
                                        'requires': 'scale_dram % 32 == 0',
                                        'regions': [{'name': 'scales [group][row]',
                                                     'when': 'n % sw.scale_block == 0 and (m * (n // '
                                                             'sw.scale_block)) % 32 == 0',
                                                     'address': 'scale_dram',
                                                     'rows': 'n // sw.scale_block',
                                                     'row_stride': 'm',
                                                     'row_bytes': 'm'},
                                                    {'name': 'scale DMA byte bound',
                                                     'when': 'n % sw.scale_block != 0 or (m * (n // '
                                                             'sw.scale_block)) % 32 != 0',
                                                     'address': 'scale_dram',
                                                     'row_bytes': '(m * n // sw.scale_block + 31) // 32 * 32'}]},
                       'LOOP_WS': {'requires': 'I > 0 and J > 0 and not resadd and not layernorm',
                                   'regions': [{'name': 'C',
                                                'address': 'C',
                                                'repeat': [['iter_J', 'C_col_tile'], ['iter_I - 1', 'C_row_tile']],
                                                'rows': 'tag_paired * ((rows_full + 1) // 2) + (1 - tag_paired) * '
                                                        'rows_full',
                                                'row_stride': 'P',
                                                'row_bytes': 'beat',
                                                'requires': 'st_pad_I < rows_full and pad_J + pair_pad < DIM and '
                                                            'C < 1 << addr_bits and C_stride < 1 << addr_bits and '
                                                            'CONFIG_CMD.store.pool_size == 0 and (iter_I - 1) * '
                                                            'C_row_tile + (iter_J - 1) * C_col_tile < 1 << 32',
                                                'when': 'stores_C'},
                                               {'name': 'C last row tile',
                                                'address': 'C + (iter_I - 1) * C_row_tile',
                                                'repeat': [['iter_J', 'C_col_tile']],
                                                'rows': 'tag_paired * ((rows_last + 1) // 2) + (1 - tag_paired) * '
                                                        'rows_last',
                                                'row_stride': 'P',
                                                'row_bytes': 'beat',
                                                'when': 'stores_C'},
                                               {'name': 'C second beats',
                                                'when': 'stores_C and tag_split and apart',
                                                'address': 'C + P // 2',
                                                'repeat': [['iter_J - 1 + last_col_full', 'C_col_tile'],
                                                           ['iter_I - 1', 'C_row_tile']],
                                                'rows': 'tag_paired * (rows_full // 2) + (1 - tag_paired) * '
                                                        'rows_full',
                                                'row_stride': 'P',
                                                'row_bytes': 'beat'},
                                               {'name': 'C last row tile, second beats',
                                                'when': 'stores_C and tag_split and apart',
                                                'address': 'C + (iter_I - 1) * C_row_tile + P // 2',
                                                'repeat': [['iter_J - 1 + last_col_full', 'C_col_tile']],
                                                'rows': 'tag_paired * (rows_last // 2) + (1 - tag_paired) * '
                                                        'rows_last',
                                                'row_stride': 'P',
                                                'row_bytes': 'beat'},
                                               {'name': 'requantizer scales',
                                                'when': '(stores_C or stores_spad) and not bf16',
                                                'address': 'scale_base',
                                                'row_bytes': '(walk_bytes + 31) // 32 * 32'}]},
                       'LOOP_CONV_WS': {'when': 'output != 0',
                                        'requires': 'batches > 0 and pochs > 0 and orows > 0 and ocols > 0 and '
                                                    'output < 1 << addr_bits and CONFIG_CMD.store.pool_size == 0 '
                                                    'and ((batches - 1) * out_rows * out_cols + (orows - 1) * '
                                                    'out_cols + (ocols - 1) // DIM * DIM) * out_stride + (pochs - '
                                                    '1) // DIM * DIM < 1 << 32',
                                        'regions': [{'name': 'output',
                                                     'address': 'output',
                                                     'repeat': [['batches', 'out_rows * out_cols * out_stride'],
                                                                ['orows', 'out_cols * out_stride'],
                                                                ['ocols // DIM', 'DIM * out_stride'],
                                                                ['(pochs + DIM - 1) // DIM', 'DIM']],
                                                     'rows': 'paired * ((DIM + 1) // 2) + (1 - paired) * DIM',
                                                     'row_stride': 'P',
                                                     'row_bytes': 'beat'},
                                                    {'name': 'output last pixel block',
                                                     'address': 'output + ocols // DIM * DIM * out_stride',
                                                     'repeat': [['batches', 'out_rows * out_cols * out_stride'],
                                                                ['orows', 'out_cols * out_stride'],
                                                                ['(pochs + DIM - 1) // DIM', 'DIM']],
                                                     'rows': 'paired * ((last_pixels + 1) // 2) + (1 - paired) * '
                                                             'last_pixels',
                                                     'row_stride': 'P',
                                                     'row_bytes': 'beat'},
                                                    {'name': 'output second beats',
                                                     'when': 'apart',
                                                     'address': 'output + P // 2',
                                                     'repeat': [['batches', 'out_rows * out_cols * out_stride'],
                                                                ['orows', 'out_cols * out_stride'],
                                                                ['ocols // DIM', 'DIM * out_stride'],
                                                                ['pochs // DIM', 'DIM']],
                                                     'rows': 'paired * (DIM // 2) + (1 - paired) * DIM',
                                                     'row_stride': 'P',
                                                     'row_bytes': 'beat'},
                                                    {'name': 'output last pixel block, second beats',
                                                     'when': 'apart',
                                                     'address': 'output + ocols // DIM * DIM * out_stride + P // '
                                                                '2',
                                                     'repeat': [['batches', 'out_rows * out_cols * out_stride'],
                                                                ['orows', 'out_cols * out_stride'],
                                                                ['pochs // DIM', 'DIM']],
                                                     'rows': 'paired * (last_pixels // 2) + (1 - paired) * '
                                                             'last_pixels',
                                                     'row_stride': 'P',
                                                     'row_bytes': 'beat'},
                                                    {'name': 'requantizer scales',
                                                     'when': 'not bf16',
                                                     'address': 'scale_base',
                                                     'row_bytes': '(walk_bytes + 31) // 32 * 32'}]}},
     'local_addresses': {'row': '_row',
                         'select': '_is_accumulator',
                         'garbage': '_garbage',
                         'memories': [['scratchpad', 'storage.ScratchpadBank.mem'],
                                      ['accumulator', 'storage.AsymmetricTwoPortSyncMem.banks']]},
     'effect_sources': ['gemmini-mx 573c801c LoopMatmul.scala:442-478,1623-1640,1908-1955,2016-2027 (tiled A, B '
                        'end, shared accumulator groups and scratchpad stores)',
                        'gemmini-mx 573c801c Controller.scala:470-488 and ScaleFactorMem.scala:236-250 (E8M0 '
                        'transfer and K group addressing)',
                        'gemmini-mx 573c801c MxRequantizer.scala:647-699 (opposite activation half for matmul, '
                        'half zero for SPAD_REQUANT)',
                        'CIRCT: storage.ScalingFactorMem.subs and storage.AsymmetricTwoPortSyncMem.banks',
                        'spec/isa_encoding.py: VPU_OPS selectors 3 and 4', 'spec/sw.py: scalar_vpu_binding',
                        'CIRCT: storage.ScratchpadBank.mem',
                        'src/main/scala/gemmini/SpadRequant.scala: SpadRequantRows, for full non-LUT E4M3 tiles',
                        'src/main/scala/gemmini/MxRequantizer.scala: group * M_rows + row, with 32-byte scale DMA '
                        'words'],
     'dataflow': {'profile': 'mx.e4m3_spad.v1',
                  'model_limits': {'spike-mx': {'accumulator_rows': 512,
                                                'source': 'sims/functional.json#options/0/binaries/gemmini-params',
                                                'spike_sha256': '437f312a1be92e0876a671a95f6863c34040c59e244f2e8092f43041dd498eff',
                                                'params_sha256': 'ffbe72e15d45ff54c28618ed0eeb76f4a816aa6b2914120b93c4963894effc0b',
                                                'extension_sha256': 'f44dcf511bab2a4e2acd8822843e762cf4b05a654450cb74c182228396f23406'}}},
     'effect_memories': {'vpu_scratchpad': {'rtl': 'storage.ScratchpadBank.mem',
                                            'rows': 'config.SCRATCHPAD_ROWS',
                                            'row_bytes': 'config.VECTOR_LANES * bytes.bf16'}},
     'command_effects': {'CONFIG_CMD': {},
                         'CONFIG_SCALE_MEM': {},
                         'LOOP_WS': {'scope': 'operand_only'},
                         'MX_LOAD_SCALES': {'scope': 'operand_only'},
                         'LOOP_WS_CONFIG_BOUNDS': {},
                         'LOOP_WS_CONFIG_SPAD_AB': {},
                         'LOAD_CMD': {'requires': 'not destination_is_accumulator and not destination_accumulate '
                                                  'and not destination_garbage and '
                                                  'CONFIG_CMD.load.stream0.pixel_repeats == 1 and '
                                                  'destination_rows <= sw.mesh_dim',
                                      'writes': [{'memory': 'vpu_scratchpad',
                                                  'row': 'destination_row',
                                                  'rows': 'destination_rows',
                                                  'columns': 'destination_columns'}],
                                      'copy_fields': ['CONFIG_CMD.load.stream0.byte_stride',
                                                      'CONFIG_CMD.load.stream0.shrunk',
                                                      'CONFIG_CMD.load.stream0.scale']},
                         'STORE_CMD': {'requires': 'not source_is_accumulator and not source_garbage and '
                                                   'CONFIG_CMD.store.pool_stride == 0 and '
                                                   'CONFIG_CMD.store.pool_size == 0',
                                       'reads': [{'memory': 'vpu_scratchpad',
                                                  'row': 'source_row',
                                                  'rows': 'source_rows',
                                                  'columns': 'source_columns'}]},
                         'VPU_EXEC': {'requires': 'not broadcast and (op == 3 or op == 4)',
                                      'reads': [{'memory': 'vpu_scratchpad',
                                                 'row': 'src1',
                                                 'rows': 'rows',
                                                 'columns': 'config.VECTOR_LANES * bytes.bf16'}],
                                      'writes': [{'memory': 'vpu_scratchpad',
                                                  'row': 'dst',
                                                  'rows': 'rows',
                                                  'columns': 'config.VECTOR_LANES * bytes.bf16'}]},
                         'SPAD_REQUANT': {'requires': 'not fp4 and not fp6 and not alt and not lut and m > 0 and '
                                                      'm % sw.mesh_dim == 0 and n >= sw.scale_block and n % '
                                                      'sw.scale_block == 0',
                                          'scope': 'operand_only',
                                          'reads': [{'memory': 'vpu_scratchpad',
                                                     'row': 'src',
                                                     'rows': 'm * n * bytes.bf16 // sw.mesh_dim',
                                                     'columns': 'sw.mesh_dim'}],
                                          'writes': [{'memory': 'vpu_scratchpad',
                                                      'row': 'dst',
                                                      'rows': 'm * n // sw.mesh_dim',
                                                      'columns': 'sw.mesh_dim'}]}},
     'config_banks': {'CONFIG_CMD.load': 'stream', 'CONFIG_CMD.execute': 'strides_only'},
     'memory_reads': {'LOAD_CMD': {'requires': 'not destination_is_accumulator and not destination_accumulate and '
                                               'not destination_garbage and CONFIG_CMD.load.stream0.pixel_repeats '
                                               '== 1 and destination_rows > 0 and destination_rows <= sw.mesh_dim '
                                               'and destination_columns > 0 and destination_columns <= '
                                               'sw.mesh_dim and host_address > 0 and host_address + '
                                               '(destination_rows - 1) * CONFIG_CMD.load.stream0.byte_stride + '
                                               'destination_columns <= 1 << 40',
                                   'regions': [{'name': 'scratchpad tile',
                                                'address': 'host_address',
                                                'rows': 'destination_rows',
                                                'row_stride': 'CONFIG_CMD.load.stream0.byte_stride',
                                                'row_bytes': 'destination_columns * bytes.operand'}]},
                      'MX_LOAD_SCALES': {'requires': 'dram % 8 == 0 and pitch % 8 == 0 and destination % 8 == 0 '
                                                     'and row_bytes >= 8 and dram + (max(rows, 1) - 1) * '
                                                     'max(pitch, row_bytes) + row_bytes <= 1 << 40',
                                         'regions': [{'name': 'E8M0 scale DMA',
                                                      'address': 'dram',
                                                      'rows': 'max(rows, 1)',
                                                      'row_stride': 'pitch + (pitch == 0) * (row_bytes // 8 * 8)',
                                                      'row_bytes': 'row_bytes // 8 * 8'}]},
                      'LOOP_WS': {'requires': 'I > 0 and J > 0 and K > 0 and not resadd and not kmix and not '
                                              'akmix and (skip_A or A < 1 << addr_bits) and (skip_B or B < 1 << '
                                              'addr_bits) and (skip_D or D < 1 << addr_bits)',
                                  'regions': [{'name': 'A',
                                               'address': 'A',
                                               'repeat': [['I - 1', 'A_stride * DIM * bytes.operand']],
                                               'rows': 'DIM',
                                               'row_stride': 'CONFIG_CMD.load.stream0.byte_stride',
                                               'row_bytes': '(K * DIM - pad_K) * bytes.operand',
                                               'when': 'loads_A and not transpose_a',
                                               'requires': '((I - 1) * A_stride + (K - 1) // A_blocks * A_blocks) '
                                                           '* DIM * bytes.operand < 1 << 32'},
                                              {'name': 'A last row tile',
                                               'address': 'A + (I - 1) * A_stride * DIM * bytes.operand',
                                               'rows': 'DIM - pad_I',
                                               'row_stride': 'CONFIG_CMD.load.stream0.byte_stride',
                                               'row_bytes': '(K * DIM - pad_K) * bytes.operand',
                                               'when': 'loads_A and not transpose_a'},
                                              {'name': 'A transposed',
                                               'address': 'A',
                                               'repeat': [['K - 1', 'A_stride * DIM * bytes.operand']],
                                               'rows': 'DIM',
                                               'row_stride': 'CONFIG_CMD.load.stream0.byte_stride',
                                               'row_bytes': '(I * DIM - pad_I) * bytes.operand',
                                               'when': 'loads_A and transpose_a',
                                               'requires': '((K - 1) * A_stride + (I - 1) // A_blocks * A_blocks) '
                                                           '* DIM * bytes.operand < 1 << 32'},
                                              {'name': 'A transposed last row tile',
                                               'address': 'A + (K - 1) * A_stride * DIM * bytes.operand',
                                               'rows': 'DIM - pad_K',
                                               'row_stride': 'CONFIG_CMD.load.stream0.byte_stride',
                                               'row_bytes': '(I * DIM - pad_I) * bytes.operand',
                                               'when': 'loads_A and transpose_a'},
                                              {'name': 'B',
                                               'when': 'loads_B and not transpose_b',
                                               'requires': '((K - 1) * B_stride + (J - 1) // B_blocks * B_blocks) '
                                                           '* DIM * bytes.operand < 1 << 32',
                                               'address': 'B',
                                               'repeat': [['K', 'B_stride * DIM * bytes.operand']],
                                               'rows': 'DIM',
                                               'row_stride': 'CONFIG_CMD.load.stream1.byte_stride',
                                               'row_bytes': '(J * DIM - pad_J) * bytes.operand'},
                                              {'name': 'B transposed',
                                               'when': 'loads_B and transpose_b',
                                               'requires': '((J - 1) * B_stride + (K - 1) // B_blocks * B_blocks) '
                                                           '* DIM * bytes.operand < 1 << 32',
                                               'address': 'B',
                                               'repeat': [['J', 'B_stride * DIM * bytes.operand']],
                                               'rows': 'DIM',
                                               'row_stride': 'CONFIG_CMD.load.stream1.byte_stride',
                                               'row_bytes': '(K * DIM - pad_K) * bytes.operand'},
                                              {'name': 'D',
                                               'address': 'D',
                                               'repeat': [['I - 1',
                                                           'D_stride * DIM * (low_d * bytes.operand + (1 - low_d) '
                                                           '* acc_bytes)']],
                                               'rows': 'DIM',
                                               'row_stride': 'CONFIG_CMD.load.stream2.byte_stride',
                                               'row_bytes': '(J * DIM - pad_J) * (low_d * bytes.operand + (1 - '
                                                            'low_d) * acc_bytes)',
                                               'when': 'loads_D',
                                               'requires': 'low_d == CONFIG_CMD.load.stream2.shrunk and ((I - 1) '
                                                           '* D_stride + (J - 1) // D_blocks * D_blocks) * DIM * '
                                                           '(low_d * bytes.operand + (1 - low_d) * acc_bytes) < 1 '
                                                           '<< 32'},
                                              {'name': 'D last row tile',
                                               'address': 'D + (I - 1) * D_stride * DIM * (low_d * bytes.operand '
                                                          '+ (1 - low_d) * acc_bytes)',
                                               'rows': 'DIM - pad_I',
                                               'row_stride': 'CONFIG_CMD.load.stream2.byte_stride',
                                               'row_bytes': '(J * DIM - pad_J) * (low_d * bytes.operand + (1 - '
                                                            'low_d) * acc_bytes)',
                                               'when': 'loads_D',
                                               'requires': 'low_d == CONFIG_CMD.load.stream2.shrunk'},
                                              {'name': 'A scales',
                                               'when': 'A_scales_loaded',
                                               'address': 'bits(A_scale, 0, 40)',
                                               'rows': 'scale_rows',
                                               'row_stride': 'bits(A_scale_stride, 0, 24) + (bits(A_scale_stride, '
                                                             '0, 24) == 0) * A_scale_row',
                                               'row_bytes': 'A_scale_row'},
                                              {'name': 'B scales',
                                               'when': 'scale_managed',
                                               'address': 'bits(B_scale, 0, 40)',
                                               'rows': 'scale_rows',
                                               'row_stride': 'bits(B_scale_stride, 0, 24) + (bits(B_scale_stride, '
                                                             '0, 24) == 0) * B_scale_row',
                                               'row_bytes': 'B_scale_row'},
                                              {'name': 'activation codebooks',
                                               'when': 'A_lut != 0',
                                               'requires': '(act_books * 2 * lut_bits_a + 7) // 8 < 128',
                                               'address': 'A_lut',
                                               'row_bytes': '(act_books * 2 * lut_bits_a + 7) // 8 * 8'},
                                              {'name': 'weight codebooks',
                                               'when': 'B_lut != 0',
                                               'requires': '(weight_books * 2 * lut_bits_b + 7) // 8 < 128',
                                               'address': 'B_lut',
                                               'row_bytes': '(weight_books * 2 * lut_bits_b + 7) // 8 * 8'}]},
                      'LOOP_CONV_WS': {'requires': 'batches > 0 and pochs > 0 and input < 1 << addr_bits and '
                                                   'weights < 1 << addr_bits and bias < 1 << addr_bits',
                                       'regions': [{'name': 'input',
                                                    'when': 'input != 0',
                                                    'requires': 'not downsample and irows_unpadded > 0 and '
                                                                'icols_unpadded > 0 and kchs > 0 and (((batches - '
                                                                '1) * in_rows * in_cols + (irows_unpadded - 1) * '
                                                                'in_cols + icols_unpadded - 1) * in_stride + kchs '
                                                                '- 1) * bytes.operand < 1 << 32',
                                                    'address': 'input',
                                                    'repeat': [['batches',
                                                                'in_rows * in_cols * in_stride * bytes.operand'],
                                                               ['irows_unpadded',
                                                                'in_cols * in_stride * bytes.operand']],
                                                    'rows': 'icols_unpadded',
                                                    'row_stride': 'in_stride * bytes.operand',
                                                    'row_bytes': 'kchs * bytes.operand'},
                                                   {'name': 'weights',
                                                    'when': 'weights != 0 and not depthwise',
                                                    'address': 'weights',
                                                    'repeat': [['krows',
                                                                'kernel_dim * in_channels * weight_stride * '
                                                                'bytes.operand'],
                                                               ['kcols',
                                                                'in_channels * weight_stride * bytes.operand']],
                                                    'rows': 'kchs',
                                                    'row_stride': 'weight_stride * bytes.operand',
                                                    'row_bytes': 'pochs * bytes.operand'},
                                                   {'name': 'weights depthwise',
                                                    'when': 'weights != 0 and depthwise',
                                                    'address': 'weights',
                                                    'repeat': [['krows', 'kernel_dim * bytes.operand'],
                                                               ['kcols', 'bytes.operand']],
                                                    'rows': 'min(DIM, kchs)',
                                                    'row_stride': 'bytes.operand',
                                                    'row_bytes': 'min(pochs, block_len * DIM) * bytes.operand'},
                                                   {'name': 'bias',
                                                    'when': 'bias != 0 and not no_bias',
                                                    'address': 'bias',
                                                    'row_bytes': 'pochs * acc_bytes'}]}}}
    binding["dataflow"]["protocol"] = _block_storage()
    binding["hardware_loops"] = {"LOOP_WS": _loop_ws(), "LOOP_CONV_WS": _loop_conv_ws()}
    return binding
