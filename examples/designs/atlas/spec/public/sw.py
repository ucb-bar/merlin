"""VMEM geometry and the instruction bindings for matrix and row operations."""

from .config import CONFIG, TILE, VMEM_BYTES, VMEM_BANKS, VMEM_LINE_BYTES, WEIGHT_SLOTS

TILE_MNK = [TILE, TILE, TILE]
WEIGHT = {'field': 'weight_slot', 'selector': 'weight_slot'}
ACC = {'field': 'accumulator', 'selector': 'accumulator'}
RESULT = {'readout': {'dtype': 'bf16.raw', 'bits': 16},
          'application': {'dtype': 'fp32.raw', 'bits': 32}, 'conversion': 'lib.numerics.e4m3.widen_bf16'}

RMS_STAGES = [
    {'role': 'square', 'instruction': 'VSQUARE_BF16', 'controls': []},
    {'role': 'row_sum', 'instruction': 'VREDSUM_ROW_BF16', 'controls': []},
    {'role': 'mul', 'instruction': 'VMUL_BF16', 'controls': []},
    {'role': 'add', 'instruction': 'VADD_BF16', 'controls': []},
    {'role': 'sqrt', 'instruction': 'VSQRT', 'controls': []},
    {'role': 'recip', 'instruction': 'VRECIP_BF16', 'controls': []},
    {'role': 'mul', 'instruction': 'VMUL_BF16', 'controls': []},
]
SOFTMAX_STAGES = [
    {'role': 'row_max', 'instruction': 'VREDMAX_ROW_BF16', 'controls': []},
    {'role': 'sub', 'instruction': 'VSUB_BF16', 'controls': []},
    {'role': 'max', 'instruction': 'VMAX_BF16', 'controls': []},
    {'role': 'exp', 'instruction': 'VEXP', 'controls': []},
    {'role': 'row_sum', 'instruction': 'VREDSUM_ROW_BF16', 'controls': []},
    {'role': 'recip', 'instruction': 'VRECIP_BF16', 'controls': []},
    {'role': 'mul', 'instruction': 'VMUL_BF16', 'controls': []},
]

SOFTWARE = {'schema': 'merlin.design.sw',
 'target': 'atlas',
 'configuration': CONFIG["parameters"],
 'memories': {'vmem': {'bytes': VMEM_BYTES,
                       'banks': VMEM_BANKS,
                       'row_elements': VMEM_LINE_BYTES,
                       'format': 'operand',
                         'address_unit': {'kind': 'word', 'bytes': 4}}},
 'address_spaces': {'host': {'unit': 'byte', 'bytes_per_unit': 1},
                    'instruction': {'unit': 'word', 'bytes_per_unit': 4},
                    'scalar': {'unit': 'byte', 'bytes_per_unit': 1},
                    'vmem_word': {'unit': 'word', 'bytes_per_unit': 4},
                    'vector': {'unit': 'line', 'bytes_per_unit': VMEM_LINE_BYTES}},
 'tile_operations': {
     'vpu_quantize_static': {'function': 'static_pack', 'tile': [TILE, TILE], 'instructions': ['VFP8PACK']},
     'mxu1_scaled_bias': {'function': 'scaled_bias', 'tile': [TILE, TILE], 'product': 'mxu1_matmul',
                          'instructions': ['VMUL_BF16', 'VADD_BF16']},
     'mxu1_scaled_bias_wide': {'function': 'scaled_bias', 'tile': [TILE, 2 * TILE], 'product': 'mxu1_matmul',
                               'instructions': ['VMUL_BF16', 'VADD_BF16']},
     'vpu_relu': {'function': 'rectify', 'tile': [TILE, TILE], 'instructions': ['VRELU']}},
 'tile_chains': {
     'starts': ['mxu0_matmul', 'mxu1_matmul', 'vpu_quantize_static'],
     'next': {'mxu0_matmul': ['mxu0_matmul'], 'mxu1_matmul': ['mxu1_matmul'],
              'vpu_quantize_static': ['mxu1_scaled_bias', 'mxu1_scaled_bias_wide'], 'mxu1_scaled_bias': ['vpu_relu'],
              'vpu_relu': ['vpu_quantize_static']},
     'program_only': ['mxu0_matmul', 'mxu1_matmul'],
     'exits': ['mxu0_matmul', 'mxu1_matmul', 'vpu_quantize_static', 'mxu1_scaled_bias', 'mxu1_scaled_bias_wide', 'vpu_relu']},
 'mappings': {
     'mxu0_matmul': {
         'operation': 'matmul', 'tile': TILE_MNK, 'reduction': 'fp8_bf16_systolic',
         'operand_storage': 'vmem', 'result_storage': 'vmem', 'transpose_weights': True,
         'weight_slots': WEIGHT_SLOTS, 'result': RESULT,
         'stages': [
             {'role': 'load_weights', 'instruction': 'VMATPUSH_W_MXU0', 'controls': [WEIGHT]},
             {'role': 'load_seed', 'instruction': 'VMATPUSH_ABF16_MXU0', 'controls': [ACC]},
             {'role': 'first_product', 'instruction': 'VMATMUL_MXU0', 'controls': [WEIGHT, ACC]},
             {'role': 'next_product', 'instruction': 'VMATMUL_ACC_MXU0', 'controls': [WEIGHT, ACC]},
             {'role': 'readout', 'instruction': 'VMATPOP_BF16_MXU0', 'controls': [ACC]},
         ]},
     'mxu1_matmul': {
         'operation': 'matmul', 'tile': TILE_MNK, 'reduction': 'anchored_dot',
         'operand_storage': 'vmem', 'result_storage': 'vmem', 'transpose_weights': True,
         'weight_slots': WEIGHT_SLOTS, 'result': RESULT,
         'stages': [
             {'role': 'load_weights', 'instruction': 'VMATPUSH_W_MXU1', 'controls': [WEIGHT]},
             {'role': 'load_seed', 'instruction': 'VMATPUSH_ABF16_MXU1', 'controls': [ACC]},
             {'role': 'first_product', 'instruction': 'VMATMUL_MXU1', 'controls': [WEIGHT, ACC]},
             {'role': 'next_product', 'instruction': 'VMATMUL_ACC_MXU1', 'controls': [WEIGHT, ACC]},
             {'role': 'readout', 'instruction': 'VMATPOP_BF16_MXU1', 'controls': [ACC]},
         ]},
     'rms_norm': {
         'operation': 'row_reduction', 'axis': -1, 'max_width': 2048,
         'reduction': 'rms_norm', 'stages': RMS_STAGES},
     'softmax': {
         'operation': 'row_reduction', 'axis': -1, 'max_width': 1024,
         'reduction': 'softmax', 'stages': SOFTMAX_STAGES},
     'softmax_rne': {
         'operation': 'row_reduction', 'axis': -1, 'max_width': 1024,
         'reduction': 'softmax_rne', 'stages': SOFTMAX_STAGES},
 },
 'programming': {'ingress': 'host_run_csr',
                 'issue_order': 'in_order',
                 'hazard_policy': 'software_scheduled',
                 'retirement': 'scalar_issue_with_asynchronous_engine_completion',
                 'wait_instructions': ['DELAY', 'DMA_WAIT_ANY'],
                 'completion': {'buffers': 'tagged_dma_retirement',
                                'result_ready': {'region': 'examples.designs.atlas.spec.block.dma.DMA.transfer'},
                                'scalar_halt': {'byte_offset': 8,
                                                'mask': 1,
                                                'read': 'examples.designs.atlas.spec.block.host.AtlasHost.csr_read'},
                                'visibility': {'unresolved': {'subject': 'platform_memory_contract',
                                                              'reason': 'Bind the DRAM aperture, cache '
                                                                        'visibility and bus response '
                                                                        'guarantees or error recovery. Drain '
                                                                        'DMA before reset or isolate all '
                                                                        'pre-reset responses, including on '
                                                                        'the reset edge.'}}}},
 'unresolved': ['MREG allocation, register-pair layout and software dependency obligations are not yet '
                'modeled by the public allocation check.',
                'Bind platform memory visibility before claiming completed device execution.']}
