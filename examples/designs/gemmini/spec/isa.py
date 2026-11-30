"""Instruction words and source-register payloads in decoder priority order.

Field rows are (name, low bit, width, optional constraints). Shared layouts
are declared once. Encoding alone does not establish legal command ordering.
"""

from merlin.contracts import fields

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
    ('dataflow', 2, 1),
    ('activation', 3, 2),
    ('strides_only', 7, 1),
    ('transpose_a', 8, 1),
    ('transpose_b', 9, 1),
    ('a_stride', 16, 16),
    ('accumulator_scale_bits', 32, 32),
])

CONFIG_EXECUTE_RS2_FIELDS = fields([
    ('input_shift', 0, 32),
    ('relu6_shift', 32, 16),
    ('c_stride', 48, 16),
])

CONFIG_LOAD_RS1_FIELDS = fields([
    ('config_type', 0, 2),
    ('shrink', 2, 1),
    ('state', 3, 2, {'maximum': 2}),
    ('pixel_repeats', 8, 5),
    ('block_stride', 16, 14),
    ('scale_bits', 32, 32),
])

CONFIG_LOAD_RS2_FIELDS = fields([
    ('host_stride_bytes', 0, 64),
])

CONFIG_STORE_RS1_FIELDS = fields([
    ('config_type', 0, 2),
    ('activation', 2, 2),
    ('pool_stride', 4, 2),
    ('pool_size', 6, 2),
    ('upper_padding', 8, 2),
    ('left_padding', 10, 2),
    ('pool_out_dim', 24, 8),
    ('pool_out_rows', 32, 8),
    ('pool_out_columns', 40, 8),
    ('out_rows', 48, 8),
    ('out_columns', 56, 8),
])

CONFIG_STORE_RS2_FIELDS = fields([
    ('host_stride_bytes', 0, 32),
    ('accumulator_scale_bits', 32, 32),
])

CONFIG_NORMALIZATION_RS1_FIELDS = fields([
    ('config_type', 0, 2),
    ('statistics_id', 8, 8),
    ('activation_msb', 16, 1),
    ('statistics_id_only', 17, 1),
    ('constant_type', 18, 1),
    ('constant', 32, 32),
])

CONFIG_NORMALIZATION_RS2_FIELDS = fields([
    ('qb', 0, 32),
    ('qc', 32, 32),
])

MVIN2_MOVE_IN_RS1_FIELDS = fields([
    ('host_address', 0, 64),
])

MVIN2_MOVE_IN_RS2_FIELDS = fields([
    ('destination_row', 0, 14),
    ('destination_garbage', 14, 1),
    ('destination_norm_command', 26, 3),
    ('destination_read_full', 29, 1),
    ('destination_accumulate', 30, 1),
    ('destination_is_accumulator', 31, 1),
    ('destination_columns', 32, 7),
    ('destination_rows', 48, 5),
])

MVOUT_MVOUT_RS2_FIELDS = fields([
    ('source_row', 0, 14),
    ('source_garbage', 14, 1),
    ('source_norm_command', 26, 3),
    ('source_read_full', 29, 1),
    ('source_accumulate', 30, 1),
    ('source_is_accumulator', 31, 1),
    ('source_columns', 32, 7),
    ('source_rows', 48, 5),
])

COMPUTE_PRELOADED_COMPUTE_RS1_FIELDS = fields([
    ('a_row', 0, 14),
    ('a_garbage', 14, 1),
    ('a_norm_command', 26, 3),
    ('a_read_full', 29, 1),
    ('a_accumulate', 30, 1),
    ('a_is_accumulator', 31, 1),
    ('a_columns', 32, 5, {'maximum': 16}),
    ('a_rows', 48, 5, {'maximum': 16}),
])

COMPUTE_PRELOADED_COMPUTE_RS2_FIELDS = fields([
    ('b_row', 0, 14),
    ('b_garbage', 14, 1),
    ('b_norm_command', 26, 3),
    ('b_read_full', 29, 1),
    ('b_accumulate', 30, 1),
    ('b_is_accumulator', 31, 1),
    ('b_columns', 32, 5, {'maximum': 16}),
    ('b_rows', 48, 5, {'maximum': 16}),
])

PRELOAD_PRELOAD_RS1_FIELDS = fields([
    ('preload_row', 0, 14),
    ('preload_garbage', 14, 1),
    ('preload_norm_command', 26, 3),
    ('preload_read_full', 29, 1),
    ('preload_accumulate', 30, 1),
    ('preload_is_accumulator', 31, 1),
    ('preload_columns', 32, 5, {'maximum': 16}),
    ('preload_rows', 48, 5, {'maximum': 16}),
])

PRELOAD_PRELOAD_RS2_FIELDS = fields([
    ('destination_row', 0, 14),
    ('destination_garbage', 14, 1),
    ('destination_norm_command', 26, 3),
    ('destination_read_full', 29, 1),
    ('destination_accumulate', 30, 1),
    ('destination_is_accumulator', 31, 1),
    ('destination_columns', 32, 5, {'maximum': 16}),
    ('destination_rows', 48, 5, {'maximum': 16}),
])

FLUSH_FLUSH_RS1_FIELDS = fields([
    ('skip', 0, 1),
])

LOOP_WS_LOOP_WS_RS1_FIELDS = fields([
    ('accumulate', 0, 1),
    ('full_c', 1, 1),
    ('low_d', 2, 1),
    ('activation', 8, 3),
    ('b_scratchpad', 16, 2),
    ('a_scratchpad', 18, 2),
])

LOOP_WS_LOOP_WS_RS2_FIELDS = fields([
    ('transpose_a', 0, 1),
    ('transpose_b', 1, 1),
    ('residual_add', 2, 1),
    ('skip_load_a', 3, 1),
    ('skip_load_b', 4, 1),
    ('skip_load_d', 5, 1),
    ('skip_execute', 6, 1),
    ('skip_store', 7, 1),
    ('advance_accumulator', 8, 1),
    ('scratchpad_only', 9, 1),
    ('c_scratchpad_address', 32, 32),
])

LOOP_WS_CONFIG_BOUNDS_LOOP_WS_CONFIG_BOUNDS_RS1_FIELDS = fields([
    ('pad_i', 0, 16),
    ('pad_j', 16, 16),
    ('pad_k', 32, 16),
])

LOOP_WS_CONFIG_BOUNDS_LOOP_WS_CONFIG_BOUNDS_RS2_FIELDS = fields([
    ('max_i', 0, 16),
    ('max_j', 16, 16),
    ('max_k', 32, 16),
])

LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS1_FIELDS = fields([
    ('a_address', 0, 64),
])

LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS2_FIELDS = fields([
    ('b_address', 0, 64),
])

LOOP_WS_CONFIG_ADDRS_DC_LOOP_WS_CONFIG_ADDRS_DC_RS1_FIELDS = fields([
    ('d_address', 0, 64),
])

LOOP_WS_CONFIG_ADDRS_DC_LOOP_WS_CONFIG_ADDRS_DC_RS2_FIELDS = fields([
    ('c_address', 0, 64),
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
    ('transpose_output_1203', 2, 1),
    ('transpose_weight_1203', 3, 1),
    ('transpose_weight_0132', 4, 1),
    ('transpose_input_3120', 5, 1),
    ('depthwise', 6, 1),
    ('max_pixels_per_row', 8, 8),
    ('b_scratchpad', 16, 2),
    ('a_scratchpad', 18, 2),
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
    ('kernel_dim', 48, 16),
])

LOOP_CONV_WS_CONFIG_2_LOOP_CONV_WS_CONFIG_2_RS2_FIELDS = fields([
    ('channels', 0, 16),
    ('columns', 16, 16),
    ('rows', 32, 16),
    ('batches', 48, 16),
])

LOOP_CONV_WS_CONFIG_3_LOOP_CONV_WS_CONFIG_3_RS1_FIELDS = fields([
    ('left_padding', 0, 16),
    ('kernel_channels', 16, 16),
    ('kernel_columns', 32, 16),
    ('kernel_rows', 48, 16),
])

LOOP_CONV_WS_CONFIG_3_LOOP_CONV_WS_CONFIG_3_RS2_FIELDS = fields([
    ('input_columns', 0, 16),
    ('pool_left_padding', 16, 8),
    ('down_padding', 24, 8),
    ('up_padding', 32, 16),
    ('right_padding', 48, 16),
])

LOOP_CONV_WS_CONFIG_4_LOOP_CONV_WS_CONFIG_4_RS1_FIELDS = fields([
    ('kernel_dilation', 0, 10),
    ('pool_down_padding', 10, 11),
    ('pool_up_padding', 21, 11),
    ('pool_right_padding', 32, 16),
    ('output_rows', 48, 16),
])

LOOP_CONV_WS_CONFIG_4_LOOP_CONV_WS_CONFIG_4_RS2_FIELDS = fields([
    ('output_columns', 0, 16),
    ('output_stride', 16, 16),
    ('weight_stride', 32, 16),
    ('input_stride', 48, 16),
])

LOOP_CONV_WS_CONFIG_5_LOOP_CONV_WS_CONFIG_5_RS1_FIELDS = fields([
    ('weight_address', 0, 64),
])

LOOP_CONV_WS_CONFIG_5_LOOP_CONV_WS_CONFIG_5_RS2_FIELDS = fields([
    ('output_address', 0, 64),
])

LOOP_CONV_WS_CONFIG_6_LOOP_CONV_WS_CONFIG_6_RS1_FIELDS = fields([
    ('bias_address', 0, 64),
])

LOOP_CONV_WS_CONFIG_6_LOOP_CONV_WS_CONFIG_6_RS2_FIELDS = fields([
    ('input_address', 0, 64),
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
    ('stride', 32, 32, {'unit': 'scratchpad_row'}),
])

LOOP_WS_CONFIG_SPAD_AB_LOOP_WS_CONFIG_SPAD_AB_RS1_FIELDS = fields([
    ('a_start', 0, 14, {'unit': 'scratchpad_row'}),
])

LOOP_WS_CONFIG_SPAD_AB_LOOP_WS_CONFIG_SPAD_AB_RS2_FIELDS = fields([
    ('b_end', 0, 15, {'unit': 'scratchpad_row'}),
])

COUNTER_OP_COUNTER_OP_RS1_FIELDS = fields([
    ('reset_counters', 0, 1),
    ('reset_snapshot', 1, 1),
    ('snapshot', 2, 1),
    ('configure', 3, 1),
    ('index', 4, 3),
    ('event', 12, 6),
    ('external', 31, 1),
])

# Compiler use: regular Gemmini's compilers (Merlin's backend and an agent's compiler) must not emit
# the hardware loops, LOOP_WS and LOOP_CONV_WS with their configuration commands. MX-Gemmini's
# compilers may (its isa.py marks the same instructions allowed). The loops stay in this catalog with
# their encodings, so CCA, the generated machine dialect and the graders still decode and name them.
# A row without "compiler_use" is allowed. Merlin authors this annotation, not the hardware source,
# so the SpecIR agreement check (examples/designs/check_source.py) leaves it out.
HARDWARE_LOOP = {
    'policy': 'forbidden',
    'reason': 'LOOP_WS and LOOP_CONV_WS hand tiling, local addressing and command order to the '
              "accelerator's own loop unrollers, which then issue MVIN, PRELOAD, COMPUTE and MVOUT "
              'commands no compiler planned or checked. A compiler for this design issues those '
              'commands itself. The loop instructions and their configuration commands stay in the ISA '
              'so programs that use them can be recognized.',
}

ISA = {
    # Frozen source configuration used to derive these instruction layouts.
    "configuration_sha256": '8aecd1baba05b3743fc63b5d4267b18c7e2cebe4e5c5b50d8154b9b301f7e95d',
    "schema": "merlin.design.isa", "target": "gemmini", "xlen": 64,
    "instructions": [
    {"id": 'CONFIG', "priority": 0, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x7b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'execute',
          'effect': 'Update A and C row strides. With strides_only clear, also update input shift, transpose flags, scale and the available dataflow and activation controls.',
          'selector': {'register': 'rs1', 'field': 'config_type', 'value': 0},
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_EXECUTE_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_EXECUTE_RS2_FIELDS},
          ]},
         {"name": 'load',
          'effect': 'Update the selected move-in state (0, 1 or 2) with the host stride, scale, shrink, block stride and pixel repeats. Preserve the other load states. A zero pixel repeat count selects one.',
          'selector': {'register': 'rs1', 'field': 'config_type', 'value': 1},
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_LOAD_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_LOAD_RS2_FIELDS},
          ]},
         {"name": 'store',
          'effect': 'Set the host row stride, activation, window size and pool stride for subsequent stores. Replace the accumulator readout scale unless all scale bits are ones. A nonzero pool stride updates the pooling geometry and pads. A zero pool stride with a nonzero window size updates the spatial extent and grid pitch for one-dimensional move-out. A zero pool stride and window size preserve the existing extent, pitch and padding.',
          'selector': {'register': 'rs1', 'field': 'config_type', 'value': 2},
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_STORE_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_STORE_RS2_FIELDS},
          ]},
         {"name": 'normalization',
          'effect': 'Set normalization constants and statistics selection.',
          'selector': {'register': 'rs1', 'field': 'config_type', 'value': 3},
          'requirement': 'The selected elaboration has no normalization hardware.',
          'availability': 'disabled',
          "registers": [
              {"register": 'rs1', "width": 64, "fields": CONFIG_NORMALIZATION_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": CONFIG_NORMALIZATION_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MVIN2', "priority": 1, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x200007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'move_in',
          'effect': 'Move the host tile into scratchpad or accumulator using the selected load state. A nonzero address with zero stride repeats the same host row. Address zero supplies zeros. Accumulator destinations read INT32 unless shrink selects INT8. The accumulate flag adds to existing accumulator data.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MVIN2_MOVE_IN_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVIN2_MOVE_IN_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MVIN', "priority": 2, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x400007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'move_in',
          'effect': 'Move the host tile into scratchpad or accumulator using the selected load state. A nonzero address with zero stride repeats the same host row. Address zero supplies zeros. Accumulator destinations read INT32 unless shrink selects INT8. The accumulate flag adds to existing accumulator data.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MVIN2_MOVE_IN_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVIN2_MOVE_IN_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MVOUT', "priority": 3, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x600007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'mvout',
          'effect': 'Transfer local data to the host using the configured byte stride. Ordinary tile stores use source_rows and source_columns. One-dimensional move-out walks the configured out_rows by out_columns grid and uses pool_out_dim as the host grid pitch. Scratchpad stores copy INT8 lanes. Ordinary accumulator stores write INT32 when source_read_full is set, or apply the configured readout to produce INT8. Full-width, spatial and pooled stores are limited to one mesh-width column block. Narrowed pooling takes the signed maximum across the window, with zero for out-of-bounds positions.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MVIN2_MOVE_IN_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVOUT_MVOUT_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'COMPUTE_PRELOADED', "priority": 4, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x800007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'compute',
          'effect': 'Multiply using the newly preloaded stationary state. In weight-stationary mode, the second compute operand seeds the dot product, with zero for a garbage address. Write the destination window selected by PRELOAD.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": COMPUTE_PRELOADED_COMPUTE_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": COMPUTE_PRELOADED_COMPUTE_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'COMPUTE_ACCUMULATE', "priority": 5, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xa00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'compute_accumulate',
          'effect': 'Multiply while retaining the current stationary state. PRELOAD supplies the destination window. Its accumulate flag selects addition to the existing accumulator.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": COMPUTE_PRELOADED_COMPUTE_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": COMPUTE_PRELOADED_COMPUTE_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'PRELOAD', "priority": 6, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xc00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'preload',
          'effect': 'Select the preloaded tile and the destination of the mesh result. In weight-stationary mode the source supplies weights when the compute refreshes stationary state. For an accumulator destination, destination_accumulate selects addition to the existing value instead of replacement.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": PRELOAD_PRELOAD_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": PRELOAD_PRELOAD_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'FLUSH', "priority": 7, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xe00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'flush',
          'effect': 'Consume the queued command and send either the skip or the retry request. Both requests invalidate cached frontend translations and request a full TLB fence. Command consumption is independent of fence acceptance. An accepted fence clears a pending translation interrupt.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": FLUSH_FLUSH_RS1_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS', "priority": 8, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1000007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws',
          'effect': 'Launch a weight-stationary matrix or residual loop and mark its configuration slot busy. Skip flags mark stages started and completed. The residual flag affects both loop slots. With scratchpad_only set, an enabled store stage selects STORE_SPAD and needs the external scratchpad writer to make C visible.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_LOOP_WS_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_LOOP_WS_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_BOUNDS', "priority": 9, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1200007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_bounds',
          'effect': 'Set matrix tile counts and trailing padding. Tile requests use the low four bits of each padding.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_BOUNDS_LOOP_WS_CONFIG_BOUNDS_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_BOUNDS_LOOP_WS_CONFIG_BOUNDS_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_ADDRS_AB', "priority": 10, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1400007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_addrs_ab',
          'effect': 'Set the host addresses of matrix operands A and B and clear scratchpad-only mode.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_AB_LOOP_WS_CONFIG_ADDRS_AB_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_ADDRS_DC', "priority": 11, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1600007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_addrs_dc',
          'effect': 'Set the host addresses of seed D and result C and clear scratchpad-only mode.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_DC_LOOP_WS_CONFIG_ADDRS_DC_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_ADDRS_DC_LOOP_WS_CONFIG_ADDRS_DC_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_STRIDES_AB', "priority": 12, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1800007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_strides_ab',
          'effect': 'Set row strides in elements for matrix operands A and B.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_AB_LOOP_WS_CONFIG_STRIDES_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_AB_LOOP_WS_CONFIG_STRIDES_AB_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'LOOP_WS_CONFIG_STRIDES_DC', "priority": 13, "encoding": "word",
     "compiler_use": HARDWARE_LOOP,
     "width": 32, "mask": 0xfe00007f, "match": 0x1a00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'loop_ws_config_strides_dc',
          'effect': 'Set row strides in elements for seed D and result C.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_DC_LOOP_WS_CONFIG_STRIDES_DC_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_STRIDES_DC_LOOP_WS_CONFIG_STRIDES_DC_RS2_FIELDS},
          ]},
     ],
    },
    {"id": 'MVIN3', "priority": 14, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0x1c00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'move_in',
          'effect': 'Move the host tile into scratchpad or accumulator using the selected load state. A nonzero address with zero stride repeats the same host row. Address zero supplies zeros. Accumulator destinations read INT32 unless shrink selects INT8. The accumulate flag adds to existing accumulator data.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": MVIN2_MOVE_IN_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": MVIN2_MOVE_IN_RS2_FIELDS},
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
          'effect': 'Launch a weight-stationary convolution and mark its configuration slot busy. A zero pixel repeat count selects one. The bias stage skips a zero pointer or uses a zero-fill command when no_bias is set with a nonzero pointer.',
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
          'effect': 'Set convolution tensor shape, stride and padding.',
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
          'effect': 'Set pooling geometry and the batch and output loop bounds.',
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
          'effect': 'Set inner kernel limits and input padding.',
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
          'effect': 'Set output bounds, kernel dilation and tensor strides.',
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
          'effect': 'Set convolution weights and output addresses.',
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
          'effect': 'Set convolution seed and input addresses.',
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
          'effect': 'Set accelerator clock enable while idle.',
          'selector': None,
          'requirement': 'The selected elaboration has no clock gate.',
          'availability': 'disabled',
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
          'effect': 'Request a local-result store with the destination row and row stride in rs1 and the source tile in rs2. The store controller emits scratchpad-directed requests and retires the source reads. Only the external scratchpad writer can write the destination tile.',
          'selector': None,
          'requirement': 'A STORE_SPAD destination write requires the external scratchpad writer.',
          'availability': 'disabled',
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
          'effect': 'Set the local A start row and exclusive B end row.',
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": LOOP_WS_CONFIG_SPAD_AB_LOOP_WS_CONFIG_SPAD_AB_RS1_FIELDS},
              {"register": 'rs2', "width": 64, "fields": LOOP_WS_CONFIG_SPAD_AB_LOOP_WS_CONFIG_SPAD_AB_RS2_FIELDS},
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
          'effect': 'The loop controller consumes the selector when a configuration slot is free. It does not update the loop configuration.',
          'selector': None,
          'requirement': 'The pinned loop decoder defines no payload or state update for this selector.',
          'availability': 'reserved',
          "registers": [
          ]},
     ],
    },
    {"id": 'COUNTER_OP', "priority": 26, "encoding": "word",
     "width": 32, "mask": 0xfe00007f, "match": 0xfc00007b,
     "operands": CONFIG_WORD_FIELDS, "operand_domains": [],
     "register_operands": [{'field': 'rd', 'register_file': 'host_gpr', 'offset': 7, 'width': 5, 'access': 'write', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xd', 'offset': 14}}, {'field': 'rs1', 'register_file': 'host_gpr', 'offset': 15, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs1', 'offset': 13}}, {'field': 'rs2', 'register_file': 'host_gpr', 'offset': 20, 'width': 5, 'access': 'read', 'span': 1, 'hardwired_zero': True, 'wait_for_readers': True, 'enable': {'field': 'xs2', 'offset': 12}}],
     "payloads": [
         {"name": 'counter_op',
          'effect': "Return the selected live or snapshotted counter in rd. Read the value before applying the requested updates. Configuration sets the selected counter's event and source and clears its local count. Configure a counter before relying on its source flag. Taking a snapshot samples every counter with the currently selected counter's source kind and each counter's own event number. The snapshot freezes readback while live counts continue. Clearing it takes priority over snapshot capture. Global reset clears counts and the snapshot, and requests external counter reset. Event selections persist unless this command also configures the selected counter.",
          'selector': None,
          'requirement': None,
          "registers": [
              {"register": 'rs1', "width": 64, "fields": COUNTER_OP_COUNTER_OP_RS1_FIELDS},
          ]},
     ],
    },
    ],
    "unresolved": ["Command lifetime and state-effect equations are not yet bound in this public format. Encoding checks do not prove legal scheduling."],
}
