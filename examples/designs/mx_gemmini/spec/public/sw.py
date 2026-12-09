"""Selected 16-lane MX matrix interfaces and native-loop resources."""

from .config import (
    CONFIG,
    SCALE_BLOCK,
    MESH_DIM,
    SCRATCHPAD_BYTES,
    SCRATCHPAD_BANKS,
    ACCUMULATOR_BYTES,
    BF16_RESULTS_PER_ROW,
    ACCUMULATOR_ROW_BYTES,
)

CONFIGURE = {"role": "configure", "instruction": "CONFIG", "controls": []}
BIND_SCALES = {"role": "bind_scales", "instruction": "LOOP_WS_CONFIG_SCALES", "controls": []}
SCALE_STRIDES = {"role": "bind_scale_strides", "instruction": "LOOP_WS_CONFIG_SCALE_STRIDES", "controls": []}
BOUNDS = {"role": "bounds", "instruction": "LOOP_WS_CONFIG_BOUNDS", "controls": []}
OPERANDS = {"role": "operands", "instruction": "LOOP_WS_CONFIG_ADDRS_AB", "controls": []}
RESULT = {"role": "result", "instruction": "LOOP_WS_CONFIG_ADDRS_DC", "controls": []}
OPERAND_STRIDES = {"role": "operand_strides", "instruction": "LOOP_WS_CONFIG_STRIDES_AB", "controls": []}
RESULT_STRIDE = {"role": "result_stride", "instruction": "LOOP_WS_CONFIG_STRIDES_DC", "controls": []}
COMPUTE = {"role": "compute", "instruction": "LOOP_WS", "controls": []}
NATIVE_STAGES = [CONFIGURE, BIND_SCALES, SCALE_STRIDES, BOUNDS, OPERANDS, RESULT, OPERAND_STRIDES, RESULT_STRIDE, COMPUTE]
INDEXING = {"loops": ["m", "n", "k"], "reduce": "k", "lhs": ["m", "k"], "rhs": ["k", "n"], "out": ["m", "n"]}
BF16_RESULT = {"readout": {"dtype": "bf16.raw", "bits": 16}, "application": {"dtype": "fp32.raw", "bits": 32}}

SOFTWARE = {'schema': 'merlin.design.sw',
 'target': 'mx_gemmini',
 'configuration': CONFIG["parameters"],
 'memories': {'scratchpad': {'bytes': SCRATCHPAD_BYTES,
                             'banks': SCRATCHPAD_BANKS,
                             'row_elements': MESH_DIM,
                             'format': 'packed_byte',
                             'address_unit': {'kind': 'local_row', 'bytes': MESH_DIM}},
              'accumulator': {'bytes': ACCUMULATOR_BYTES,
                              'banks': None,
                              'row_elements': BF16_RESULTS_PER_ROW,
                              'format': 'bf16',
                              'address_unit': {'kind': 'local_row', 'bytes': ACCUMULATOR_ROW_BYTES}}},
 # DIM=16 RTL configuration (ConfigsFP.scala and ScaleFactorMem.scala).
 # The loop owns placement within this storage. This describes physical banks.
 'storage_resources': {'scale_memory': {'bytes': 16 * 1024,
                                        'banks': 8,
                                        'row_bytes': 16,
                                        'rtl_fact': 'storage.ScalingFactorMem.subs'}},
 'address_spaces': {'host': {'unit': 'byte', 'bytes_per_unit': 1},
                    'scratchpad': {'unit': 'local_row', 'bytes_per_unit': MESH_DIM},
                    'accumulator': {'unit': 'local_row', 'bytes_per_unit': ACCUMULATOR_ROW_BYTES}},
 'mappings': {'projection': {'operation': 'matmul',
                             'tile': [MESH_DIM, MESH_DIM, MESH_DIM],
                             'reduction': 'mx_fp8',
                             'indexing': INDEXING,
                             'retained_inputs': ['rhs'],
                             'operand_storage': 'scratchpad',
                             'result_storage': 'accumulator',
                             'transpose_weights': False,
                             'weight_slots': None,
                             'result': BF16_RESULT,
                             'stages': NATIVE_STAGES},
            "matmul_fp4": {
                "operation": "matmul", "tile": [2 * MESH_DIM, 2 * MESH_DIM, SCALE_BLOCK],
                "reduction": "mx_fp4", "indexing": INDEXING, "retained_inputs": [],
                "operand_storage": "scratchpad", "result_storage": "accumulator",
                "transpose_weights": False, "weight_slots": None, "result": BF16_RESULT,
                "stages": NATIVE_STAGES,
            },
            "matmul_fp6_lut": {
                "operation": "matmul", "tile": [2 * MESH_DIM, 2 * MESH_DIM, SCALE_BLOCK],
                "reduction": "mx_fp6_lut", "indexing": INDEXING, "retained_inputs": [],
                "operand_storage": "scratchpad", "result_storage": "accumulator",
                "transpose_weights": False, "weight_slots": None, "result": BF16_RESULT,
                "stages": [
                    CONFIGURE,
                    {"role": "load_activation_codebooks", "instruction": "MX_LOAD_LUT", "controls": []},
                    {"role": "bind_weight_codebooks", "instruction": "LOOP_WS_CONFIG_LUTS", "controls": []},
                    BIND_SCALES, SCALE_STRIDES, BOUNDS, OPERANDS, RESULT, OPERAND_STRIDES, RESULT_STRIDE, COMPUTE,
                ],
            }},
 'programming': {'ingress': 'rocc_ready_valid',
                 'issue_order': 'dependency_ready_per_queue',
                 'hazard_policy': 'reservation_station',
                 'wait_instructions': [],
                 'retirement': 'fence_before_host_observation',
                 'completion': {'unresolved': 'Fence before host observation. Bind the selected MX hardware '
                                              'and platform completion event.'}},
 'unresolved': ['The source host profile specifies accumulator row capacity but not its bank partition.',
                'The native loop owns weight reuse; a software-visible PE weight-slot count is unspecified.',
                'Native projection uses separate scale and codebook windows per loop half. See '
                'config.py for limits. The physical scale banks do not define the logical window mapping '
                'or arbitration. The minimum tile-storage check covers the matrix data tiles.',
                'The native projection uses hardware-loop instructions. These are description data, not a '
                'new Merlin backend.',
                'Bind the selected MX hardware implementation and memory visibility before claiming device '
                'execution.']}
