"""RV64 RoCC words and register payloads for the selected 16-lane MX profile.

Field rows are (name, low bit, width, optional constraints). Disabled and
reserved selectors remain visible as descriptions, not executable capabilities.
"""

from merlin.contracts import fields
from .config import ROW_ADDRESS_BITS

CONFIG_WORD_FIELDS = fields([
    ('rd', 7, 5),
    ('xs2', 12, 1),
    ('xs1', 13, 1),
    ('xd', 14, 1),
    ('rs1', 15, 5),
    ('rs2', 20, 5),
])

CONFIG_EXECUTE_RS1_FIELDS = fields([
    ('config_type', 0, 2),
    ('ws', 2, 1),
    ('activation', 3, 2),
    ('lut', 5, 1),
    ('alt_format', 6, 1),
    ('strides_only', 7, 1),
    ('transpose_a', 8, 1),
    ('transpose_b', 9, 1),
    ('a_format', 10, 2),
    ('b_format', 12, 2),
    ('out_format', 14, 2),
    ('a_stride', 16, 15),
    ('weight_alt_xor', 31, 1),
    ('scale', 32, 32),
])

CONFIG_EXECUTE_RS2_FIELDS = fields([
    ('shift', 0, 32),
    ('relu6_shift', 32, 16),
    ('c_stride', 48, 16),
])

CONFIG_LOAD_RS1_FIELDS = fields([
    ('config_type', 0, 2),
    ('shrunk', 2, 1),
    ('stream', 3, 2),
    ('pixel_repeats', 8, 8),
    ('block_stride', 16, 16),
    ('scale', 32, 32),
])

CONFIG_LOAD_RS2_FIELDS = fields([
    ('byte_stride', 0, 64),
])

CONFIG_STORE_RS1_FIELDS = fields([
    ('config_type', 0, 2),
    ('activation', 2, 2),
    ('pool_stride', 4, 2),
    ('pool_size', 6, 2),
    ('up_pad', 8, 2),
    ('left_pad', 10, 2),
    ('pool_out_dim', 24, 8),
    ('pool_rows', 32, 8),
    ('pool_cols', 40, 8),
    ('out_rows', 48, 8),
    ('out_cols', 56, 8),
])

CONFIG_STORE_RS2_FIELDS = fields([
    ('byte_stride', 0, 32),
    ('scale', 32, 32),
])

CONFIG_NORM_RS1_FIELDS = fields([
    ('config_type', 0, 2),
    ('stat_id', 8, 8),
    ('act_msb', 16, 1),
    ('stat_id_only', 17, 1),
    ('q_const_type', 18, 1),
    ('q_const', 32, 32),
])

CONFIG_NORM_RS2_FIELDS = fields([
    ('qb', 0, 32),
    ('qc', 32, 32),
])

MVIN2_MVIN2_RS1_FIELDS = fields([
    ('host_address', 0, 64),
])

MVIN2_MVIN2_RS2_FIELDS = fields([
    ('destination_row', 0, 14),
    ('destination_garbage', 14, 1),
    ('destination_norm_command', 26, 3),
    ('destination_read_full', 29, 1),
    ('destination_accumulate', 30, 1),
    ('destination_is_accumulator', 31, 1),
    ('destination_columns', 32, 7),
    ('destination_rows', 48, 6),
])

MVOUT_MVOUT_RS2_FIELDS = fields([
    ('source_row', 0, 14),
    ('source_garbage', 14, 1),
    ('source_norm_command', 26, 3),
    ('source_read_full', 29, 1),
    ('source_accumulate', 30, 1),
    ('source_is_accumulator', 31, 1),
    ('source_columns', 32, 7),
    ('source_rows', 48, 6),
    ('mx_chunk_id', 54, 3),
    ('reuse_tiled', 57, 1),
])

COMPUTE_PRELOADED_COMPUTE_PRELOADED_RS1_FIELDS = fields([
    ('a_row', 0, 14),
    ('a_garbage', 14, 1),
    ('a_norm_command', 26, 3),
    ('a_read_full', 29, 1),
    ('a_accumulate', 30, 1),
    ('a_is_accumulator', 31, 1),
    ('a_columns', 32, 5),
    ('a_rows', 48, 5),
])

COMPUTE_PRELOADED_COMPUTE_PRELOADED_RS2_FIELDS = fields([
    ('b_row', 0, 14),
    ('b_garbage', 14, 1),
    ('b_norm_command', 26, 3),
    ('b_read_full', 29, 1),
    ('b_accumulate', 30, 1),
    ('b_is_accumulator', 31, 1),
    ('b_columns', 32, 5),
    ('b_rows', 48, 5),
])

PRELOAD_PRELOAD_RS1_FIELDS = fields([
    ('preload_row', 0, 14),
    ('preload_garbage', 14, 1),
    ('preload_norm_command', 26, 3),
    ('preload_read_full', 29, 1),
    ('preload_accumulate', 30, 1),
    ('preload_is_accumulator', 31, 1),
    ('preload_columns', 32, 5),
    ('preload_rows', 48, 5),
])

PRELOAD_PRELOAD_RS2_FIELDS = fields([
    ('destination_row', 0, 14),
    ('destination_garbage', 14, 1),
    ('destination_norm_command', 26, 3),
    ('destination_read_full', 29, 1),
    ('destination_accumulate', 30, 1),
    ('destination_is_accumulator', 31, 1),
    ('destination_columns', 32, 5),
    ('destination_rows', 48, 5),
])

FLUSH_FLUSH_RS1_FIELDS = fields([
    ('skip', 0, 1),
])

LOOP_WS_LOOP_WS_RS1_FIELDS = fields([
    ('accumulate', 0, 1),
    ('full_c', 1, 1),
    ('low_d', 2, 1),
    ('activation', 8, 3),
    ('b_half', 16, 2),
    ('a_half', 18, 2),
])

LOOP_WS_LOOP_WS_RS2_FIELDS = fields([
    ('transpose_a', 0, 1),
    ('transpose_b', 1, 1),
    ('resadd', 2, 1),
    ('skip_stages', 3, 5),
    ('inc_acc_address', 8, 1),
    ('spad_only', 9, 1),
    ('reuse_tiled', 10, 1),
    ('lut_per_k_block', 12, 1),
    ('c_spad_row', 32, 32),
])

LOOP_WS_CONFIG_BOUNDS_LOOP_WS_CONFIG_BOUNDS_RS1_FIELDS = fields([
    ('pad_i', 0, 16),
    ('pad_j', 16, 16),
    ('pad_k', 32, 16),
])

LOOP_WS_CONFIG_BOUNDS_LOOP_WS_CONFIG_BOUNDS_RS2_FIELDS = fields([
    ('i', 0, 16),
    ('j', 16, 16),
    ('k', 32, 16),
])

LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS1_FIELDS = fields([
    ('a', 0, 64),
])

LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS2_FIELDS = fields([
    ('b', 0, 64),
])

LOOP_WS_CONFIG_ADDRS_DC_LOOP_WS_CONFIG_ADDRS_DC_RS1_FIELDS = fields([
    ('d', 0, 64),
])

LOOP_WS_CONFIG_ADDRS_DC_LOOP_WS_CONFIG_ADDRS_DC_RS2_FIELDS = fields([
    ('c', 0, 64),
])

LOOP_WS_CONFIG_STRIDES_AB_LOOP_WS_CONFIG_STRIDES_AB_RS1_FIELDS = fields([
    ('a_stride', 0, 64),
])

LOOP_WS_CONFIG_STRIDES_AB_LOOP_WS_CONFIG_STRIDES_AB_RS2_FIELDS = fields([
    ('b_stride', 0, 64),
])

LOOP_WS_CONFIG_STRIDES_DC_LOOP_WS_CONFIG_STRIDES_DC_RS1_FIELDS = fields([
    ('d_stride', 0, 64),
])

LOOP_WS_CONFIG_STRIDES_DC_LOOP_WS_CONFIG_STRIDES_DC_RS2_FIELDS = fields([
    ('c_stride', 0, 64),
])

LOOP_CONV_WS_LOOP_CONV_WS_RS1_FIELDS = fields([
    ('no_bias', 0, 1),
    ('rotate_weights', 1, 1),
    ('transpose_output', 2, 1),
    ('transpose_weights_1203', 3, 1),
    ('transpose_weights_0132', 4, 1),
    ('transpose_input', 5, 1),
    ('depthwise', 6, 1),
    ('pixels_per_row', 8, 8),
    ('b_half', 16, 2),
    ('a_half', 18, 2),
])

LOOP_CONV_WS_LOOP_CONV_WS_RS2_FIELDS = fields([
    ('no_pool', 0, 1),
    ('downsample', 1, 1),
    ('input_dilated', 2, 1),
    ('activation', 3, 2),
])

LOOP_CONV_WS_CONFIG_1_LOOP_CONV_WS_CONFIG_1_RS1_FIELDS = fields([
    ('batch', 0, 16),
    ('input_rows', 16, 16),
    ('input_channels', 32, 16),
    ('output_channels', 48, 16),
])

LOOP_CONV_WS_CONFIG_1_LOOP_CONV_WS_CONFIG_1_RS2_FIELDS = fields([
    ('output_rows', 0, 16),
    ('pool_output_rows', 16, 16),
    ('output_columns', 32, 16),
    ('stride', 48, 8),
    ('padding', 56, 8),
])

LOOP_CONV_WS_CONFIG_2_LOOP_CONV_WS_CONFIG_2_RS1_FIELDS = fields([
    ('pool_padding', 0, 8),
    ('pool_stride', 8, 8),
    ('pool_size', 16, 16),
    ('pool_output_columns', 32, 16),
    ('kernel_size', 48, 16),
])

LOOP_CONV_WS_CONFIG_2_LOOP_CONV_WS_CONFIG_2_RS2_FIELDS = fields([
    ('channels', 0, 16),
    ('columns', 16, 16),
    ('rows', 32, 16),
    ('batches', 48, 16),
])

LOOP_CONV_WS_CONFIG_3_LOOP_CONV_WS_CONFIG_3_RS1_FIELDS = fields([
    ('left_pad', 0, 16),
    ('kernel_channels', 16, 16),
    ('kernel_cols', 32, 16),
    ('kernel_rows', 48, 16),
])

LOOP_CONV_WS_CONFIG_3_LOOP_CONV_WS_CONFIG_3_RS2_FIELDS = fields([
    ('input_cols', 0, 16),
    ('pool_left_pad', 16, 8),
    ('down_pad', 24, 8),
    ('up_pad', 32, 16),
    ('right_pad', 48, 16),
])

LOOP_CONV_WS_CONFIG_4_LOOP_CONV_WS_CONFIG_4_RS1_FIELDS = fields([
    ('kernel_dilation', 0, 10),
    ('pool_down_pad', 10, 11),
    ('pool_up_pad', 21, 11),
    ('pool_right_pad', 32, 16),
    ('output_rows', 48, 16),
])

LOOP_CONV_WS_CONFIG_4_LOOP_CONV_WS_CONFIG_4_RS2_FIELDS = fields([
    ('output_cols', 0, 16),
    ('output_stride', 16, 16),
    ('weight_stride', 32, 16),
    ('input_stride', 48, 16),
])

LOOP_CONV_WS_CONFIG_5_LOOP_CONV_WS_CONFIG_5_RS1_FIELDS = fields([
    ('weights', 0, 64),
])

LOOP_CONV_WS_CONFIG_5_LOOP_CONV_WS_CONFIG_5_RS2_FIELDS = fields([
    ('output', 0, 64),
])

LOOP_CONV_WS_CONFIG_6_LOOP_CONV_WS_CONFIG_6_RS1_FIELDS = fields([
    ('bias', 0, 64),
])

LOOP_CONV_WS_CONFIG_6_LOOP_CONV_WS_CONFIG_6_RS2_FIELDS = fields([
    ('input', 0, 64),
])

CLKGATE_EN_CLKGATE_EN_RS1_FIELDS = fields([
    ('enable', 0, 1),
])

STORE_SPAD_STORE_SPAD_RS1_FIELDS = fields([
    ('destination_row', 0, 14),
    ('destination_garbage', 14, 1),
    ('destination_norm_command', 26, 3),
    ('destination_read_full', 29, 1),
    ('destination_accumulate', 30, 1),
    ('destination_is_accumulator', 31, 1),
    ('stride', 32, 32),
])

CONFIG_SCALE_MEM_CONFIG_SCALE_MEM_RS1_FIELDS = fields([
    ('dram', 0, 33),
    ('i', 33, 9),
    ('j', 42, 9),
    ('k', 51, 9),
    ('act_half', 60, 1),
    ('weight_half', 61, 1),
    ('counter_reset', 62, 1),
    ('resident', 63, 1),
])

CONFIG_SCALE_MEM_CONFIG_SCALE_MEM_RS2_FIELDS = fields([
    ('lut_log2_rows', 0, 16),
    ('wait', 16, 1),
    ('managed', 17, 1),
    ('act_in_place', 18, 1),
])

MX_LOAD_SCALES_MX_LOAD_SCALES_RS1_FIELDS = fields([
    ('dram', 0, 40),
    ('pitch', 40, 24),
])

MX_LOAD_SCALES_MX_LOAD_SCALES_RS2_FIELDS = fields([
    ('row_bytes', 0, 32),
    ('select', 32, 1),
    ('destination', 33, 13),
    ('rows', 46, 8),
    ('gated', 54, 1),
])

MX_READ_SMEM_MX_READ_SMEM_RS1_FIELDS = fields([
    ('dram', 0, 64),
])

MX_READ_SMEM_MX_READ_SMEM_RS2_FIELDS = fields([
    ('bf16_offset', 0, 32),
    ('bf16_count', 32, 32),
])

MX_LOAD_LUT_MX_LOAD_LUT_RS2_FIELDS = fields([
    ('books', 0, 32),
    ('bank', 32, 2),
    ('entry_bits', 34, 6),
])

LOOP_WS_CONFIG_KMIX_LOOP_WS_CONFIG_KMIX_RS2_FIELDS = fields([
    ('stride', 0, 62),
    ('alt', 62, 1),
    ('direct_fp6', 63, 1),
])

LOOP_WS_CONFIG_KMASK_LOOP_WS_CONFIG_KMASK_RS1_FIELDS = fields([
    ('low64', 0, 64),
])

LOOP_WS_CONFIG_KMASK_LOOP_WS_CONFIG_KMASK_RS2_FIELDS = fields([
    ('high64', 0, 64),
])

MX_SCALE_FMT_MX_SCALE_FMT_RS1_FIELDS = fields([
    ('a', 0, 3),
    ('b', 3, 3),
    ('output', 6, 3),
])

MX_SCALE_FMT_MX_SCALE_FMT_RS2_FIELDS = fields([
    ('a_base', 0, 8),
    ('b_base', 8, 8),
    ('output_base', 16, 8),
])

LOOP_WS_CONFIG_KMIX_A_LOOP_WS_CONFIG_KMIX_A_RS2_FIELDS = fields([
    ('alt', 62, 1),
    ('direct_fp6', 63, 1),
])

COUNTER_OP_COUNTER_OP_RS1_FIELDS = fields([
    ('reset_counters', 0, 1),
    ('reset_snapshot', 1, 1),
    ('snapshot', 2, 1),
    ('configure', 3, 1),
    ('counter', 4, 3),
    ('event', 12, 6),
    ('external', 31, 1),
])

VPU_EXEC_VPU_EXEC_RS1_FIELDS = fields([
    ('src1', 0, ROW_ADDRESS_BITS),
    ('src2', ROW_ADDRESS_BITS, ROW_ADDRESS_BITS),
    ('dst', 2 * ROW_ADDRESS_BITS, ROW_ADDRESS_BITS),
    ('rows', 3 * ROW_ADDRESS_BITS, 16),
])

VPU_EXEC_VPU_EXEC_RS2_FIELDS = fields([
    ('op', 0, 4),
    ('broadcast', 4, 1),
    ('row_length', 5, 10),
    ('immediate', 16, 16),
])

SPAD_REQUANT_SPAD_REQUANT_RS1_FIELDS = fields([
    ('src', 0, ROW_ADDRESS_BITS),
    ('dst', ROW_ADDRESS_BITS, ROW_ADDRESS_BITS),
    ('tiled', 2 * ROW_ADDRESS_BITS, 1),
    ('resident', 2 * ROW_ADDRESS_BITS + 1, 1),
    ('scale_dram', 2 * ROW_ADDRESS_BITS + 2, min(33, 62 - 2 * ROW_ADDRESS_BITS)),
])

SPAD_REQUANT_SPAD_REQUANT_RS2_FIELDS = fields([
    ('m', 0, 16),
    ('n', 16, 16),
    ('fp4', 32, 1),
    ('lut', 33, 1),
    ('fp6', 34, 1),
    ('alt', 35, 1),
    ('lut_log2_rows', 36, 5),
])

# Compiler use: unlike regular Gemmini, whose isa.py forbids them, MX-Gemmini's compilers (Merlin's
# backend and an agent's compiler) may emit the hardware loops: LOOP_WS and LOOP_CONV_WS with their
# configuration commands, including the MX-only scale, codebook and mixed-K ones. A row without
# "compiler_use" is allowed too; these rows say so explicitly because the two designs differ here.
# Merlin authors this annotation, not the hardware source, so the SpecIR agreement check
# (examples/designs/check_source.py) leaves it out.
HARDWARE_LOOP = {
    'policy': 'allowed',
    'reason': 'MX-Gemmini issues a projection as one native weight-stationary loop: the loop unrollers '
              'sequence the scale and codebook bindings with the moves and computes, and the projection '
              'mapping in sw.py is written with LOOP_WS and its configuration commands. A compiler for '
              'this design may emit the loop instructions and their configuration commands.',
}

ISA = {
    # Frozen source configuration used to derive these instruction layouts.
    "configuration_sha256": '40588154257a3241ccd1c05cdc4983a443d6d3ce7bcf7595c94bd95a0bae2c35',
    "schema": "merlin.design.isa", "target": "mx_gemmini", "xlen": 64,
    "instructions": [
    {"id": 'CONFIG', "priority": 0, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x7b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'execute',
          'effect': 'Configure the mesh dataflow, operand formats and strides.',
          'selector': {'register': 'rs1', 'field': 'config_type', 'value': 0},
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_EXECUTE_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_EXECUTE_RS2_FIELDS},
          ]},
         {"name": 'load',
          'effect': 'Configure one load stream.',
          'selector': {'register': 'rs1', 'field': 'config_type', 'value': 1},
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_LOAD_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_LOAD_RS2_FIELDS},
          ]},
         {"name": 'store',
          'effect': 'Configure output layout, pooling and scale.',
          'selector': {'register': 'rs1', 'field': 'config_type', 'value': 2},
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_STORE_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_STORE_RS2_FIELDS},
          ]},
         {"name": 'norm',
          'effect': 'Configure normalization statistics.',
          'selector': {'register': 'rs1', 'field': 'config_type', 'value': 3},
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_NORM_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_NORM_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MVIN2', "priority": 1, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x200007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mvin2',
          'effect': 'Transfer a tile using the configured load or store stream.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MVIN2_MVIN2_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVIN2_MVIN2_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MVIN', "priority": 2, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x400007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mvin',
          'effect': 'Transfer a tile using the configured load or store stream.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MVIN2_MVIN2_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVIN2_MVIN2_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MVOUT', "priority": 3, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x600007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mvout',
          'effect': 'Transfer a tile using the configured load or store stream.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MVIN2_MVIN2_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVOUT_MVOUT_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MVIN3', "priority": 4, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x1c00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mvin3',
          'effect': 'Transfer a tile using the configured load or store stream.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MVIN2_MVIN2_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVIN2_MVIN2_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'COMPUTE_PRELOADED', "priority": 5, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x800007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'compute_preloaded',
          'effect': 'Compute with newly preloaded operands.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": COMPUTE_PRELOADED_COMPUTE_PRELOADED_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": COMPUTE_PRELOADED_COMPUTE_PRELOADED_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'COMPUTE_ACCUMULATE', "priority": 6, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xa00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'compute_accumulate',
          'effect': 'Compute with the resident operands.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": COMPUTE_PRELOADED_COMPUTE_PRELOADED_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": COMPUTE_PRELOADED_COMPUTE_PRELOADED_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'PRELOAD', "priority": 7, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xc00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'preload',
          'effect': 'Preload mesh operands and select output.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": PRELOAD_PRELOAD_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": PRELOAD_PRELOAD_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'FLUSH', "priority": 8, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xe00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'flush',
          'effect': 'Flush translation state.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": FLUSH_FLUSH_RS1_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS', "priority": 9, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1000007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws',
          'effect': 'Launch the configured weight-stationary loop.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_LOOP_WS_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_LOOP_WS_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_BOUNDS', "priority": 10, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1200007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_bounds',
          'effect': 'Set loop padding and tile counts.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_BOUNDS_LOOP_WS_CONFIG_BOUNDS_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_BOUNDS_LOOP_WS_CONFIG_BOUNDS_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_ADDRS_AB', "priority": 11, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1400007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_addrs_ab',
          'effect': 'Set operand base addresses.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_ADDRS_DC', "priority": 12, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1600007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_addrs_dc',
          'effect': 'Set bias and result addresses.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_DC_LOOP_WS_CONFIG_ADDRS_DC_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_DC_LOOP_WS_CONFIG_ADDRS_DC_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_STRIDES_AB', "priority": 13, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1800007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_strides_ab',
          'effect': 'Set operand row pitches.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_AB_LOOP_WS_CONFIG_STRIDES_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_AB_LOOP_WS_CONFIG_STRIDES_AB_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_STRIDES_DC', "priority": 14, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1a00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_strides_dc',
          'effect': 'Set bias and result row pitches.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_DC_LOOP_WS_CONFIG_STRIDES_DC_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_DC_LOOP_WS_CONFIG_STRIDES_DC_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_CONV_WS', "priority": 15, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1e00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_conv_ws',
          'effect': 'Launch the configured convolution.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_CONV_WS_LOOP_CONV_WS_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_CONV_WS_LOOP_CONV_WS_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_CONV_WS_CONFIG_1', "priority": 16, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x2000007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_conv_ws_config_1',
          'effect': 'Set input and output geometry.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_CONV_WS_CONFIG_1_LOOP_CONV_WS_CONFIG_1_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_CONV_WS_CONFIG_1_LOOP_CONV_WS_CONFIG_1_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_CONV_WS_CONFIG_2', "priority": 17, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x2200007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_conv_ws_config_2',
          'effect': 'Set pooling, kernel and output tile extents.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_CONV_WS_CONFIG_2_LOOP_CONV_WS_CONFIG_2_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_CONV_WS_CONFIG_2_LOOP_CONV_WS_CONFIG_2_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_CONV_WS_CONFIG_3', "priority": 18, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x2400007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_conv_ws_config_3',
          'effect': 'Set kernel tile extents and padding.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_CONV_WS_CONFIG_3_LOOP_CONV_WS_CONFIG_3_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_CONV_WS_CONFIG_3_LOOP_CONV_WS_CONFIG_3_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_CONV_WS_CONFIG_4', "priority": 19, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x2600007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_conv_ws_config_4',
          'effect': 'Set output bounds, kernel dilation and strides.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_CONV_WS_CONFIG_4_LOOP_CONV_WS_CONFIG_4_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_CONV_WS_CONFIG_4_LOOP_CONV_WS_CONFIG_4_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_CONV_WS_CONFIG_5', "priority": 20, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x2800007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_conv_ws_config_5',
          'effect': 'Set weights and output addresses.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_CONV_WS_CONFIG_5_LOOP_CONV_WS_CONFIG_5_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_CONV_WS_CONFIG_5_LOOP_CONV_WS_CONFIG_5_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_CONV_WS_CONFIG_6', "priority": 21, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x2a00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_conv_ws_config_6',
          'effect': 'Set bias and input addresses.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_CONV_WS_CONFIG_6_LOOP_CONV_WS_CONFIG_6_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_CONV_WS_CONFIG_6_LOOP_CONV_WS_CONFIG_6_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'CLKGATE_EN', "priority": 22, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x2c00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'clkgate_en',
          'effect': 'Select clock gating.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CLKGATE_EN_CLKGATE_EN_RS1_FIELDS},
          ]},
     ],
    },
    {"id": 'STORE_SPAD', "priority": 23, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x2e00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'store_spad',
          'effect': 'Store to scratchpad.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": STORE_SPAD_STORE_SPAD_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVOUT_MVOUT_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_SPAD_AB', "priority": 24, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x3000007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_spad_ab',
          'effect': 'Set local operand addresses.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_SPAD_C', "priority": 25, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x3200007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_spad_c',
          'effect': 'Consume the selector without updating the loop configuration.',
          'selector': None,
          'requirement': 'The selected loop controller has no payload for this selector.',
          'availability': 'reserved',
          "registers": [
          ]},
     ],
    },
    {"id": 'CONFIG_SCALE_MEM', "priority": 26, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x3400007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'config_scale_mem',
          'effect': 'Select scale windows, tile bounds and LUT granularity.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_SCALE_MEM_CONFIG_SCALE_MEM_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_SCALE_MEM_CONFIG_SCALE_MEM_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MX_LOAD_SCALES', "priority": 27, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x3600007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mx_load_scales',
          'effect': 'DMA scale rows into the selected scale window.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MX_LOAD_SCALES_MX_LOAD_SCALES_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MX_LOAD_SCALES_MX_LOAD_SCALES_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MX_READ_SMEM', "priority": 28, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x3800007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mx_read_smem',
          'effect': 'Drain BF16 values to host memory.',
          'selector': None,
          'requirement': 'The selected RTL decodes no funct 28: GemminiISA.scala names it, but no controller compares against it and the reservation station accepts no such command.',
          'availability': 'disabled',
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MX_READ_SMEM_MX_READ_SMEM_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MX_READ_SMEM_MX_READ_SMEM_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MX_LOAD_LUT', "priority": 29, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x3a00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mx_load_lut',
          'effect': 'Load little-endian packed 16-entry codebooks.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MX_READ_SMEM_MX_READ_SMEM_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MX_LOAD_LUT_MX_LOAD_LUT_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MX_LUT_DISABLE', "priority": 30, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x3c00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mx_lut_disable',
          'effect': 'Disable runtime LUT use.',
          'selector': None,
          'requirement': None,
          "registers": [
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_SCALES', "priority": 31, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x3e00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_scales',
          'effect': 'Bind scale planes to the loop.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_SCALE_STRIDES', "priority": 32, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x4000007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_scale_strides',
          'effect': 'Bind scale byte pitches.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_AB_LOOP_WS_CONFIG_STRIDES_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_AB_LOOP_WS_CONFIG_STRIDES_AB_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_LUTS', "priority": 33, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x4600007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_luts',
          'effect': 'Bind activation and weight codebooks.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_KMIX', "priority": 34, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x4800007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_kmix',
          'effect': 'Select alternate B and direct FP6 subformat.',
          'selector': None,
          'requirement': 'Mixed-K execution needs DIM >= 16, supported operand formats and at most 16 low-precision K blocks.',
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS2_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_KMIX_LOOP_WS_CONFIG_KMIX_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_KMASK', "priority": 35, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x4a00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_kmask',
          'effect': 'Select low precision per 32-element K block.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_KMASK_LOOP_WS_CONFIG_KMASK_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_KMASK_LOOP_WS_CONFIG_KMASK_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MX_SCALE_FMT', "priority": 36, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x4c00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mx_scale_fmt',
          'effect': 'Select scale codecs and signed exponent-base byte patterns.',
          'selector': None,
          'requirement': 'The four decoder mesh profiles use fixed E8M0 scale decoding.',
          'availability': 'disabled',
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MX_SCALE_FMT_MX_SCALE_FMT_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MX_SCALE_FMT_MX_SCALE_FMT_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_KMIX_A', "priority": 37, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x4e00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_kmix_a',
          'effect': 'Select alternate A using the primary row stride.',
          'selector': None,
          'requirement': 'Mixed-K execution needs DIM >= 16, loop-managed activation scales, no A transpose and no row padding.',
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_KMIX_A_LOOP_WS_CONFIG_KMIX_A_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'QUEUE_FREE', "priority": 38, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xfa00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'queue_free',
          'effect': 'Return free raw command queue entries in rd.',
          'selector': None,
          'requirement': None,
          "registers": [
          ]},
     ],
    },
    {"id": 'COUNTER_OP', "priority": 39, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xfc00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'counter_op',
          'effect': 'Read the selected live or snapshotted counter in rd and apply requested updates.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": COUNTER_OP_COUNTER_OP_RS1_FIELDS},
          ]},
     ],
    },
    {"id": 'VPU_EXEC', "priority": 40, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x4200007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'vpu_exec',
          'effect': 'Operate on BF16 scratchpad rows.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": VPU_EXEC_VPU_EXEC_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": VPU_EXEC_VPU_EXEC_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'SPAD_REQUANT', "priority": 41, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x4400007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'spad_requant',
          'effect': 'Convert BF16 rows to packed operands and block scales.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": SPAD_REQUANT_SPAD_REQUANT_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": SPAD_REQUANT_SPAD_REQUANT_RS2_FIELDS},
          ]},
     ],
    },
    ],
    "unresolved": ["Hardware lifecycle, command effects and optional-feature legality are not bound to public executable equations."],
}
