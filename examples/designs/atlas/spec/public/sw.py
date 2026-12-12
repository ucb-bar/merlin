"""VMEM geometry and instruction bindings for matrices and vectors."""

from .config import (
    CONFIG,
    TILE,
    VMEM_BANKS,
    VMEM_BYTES,
    VMEM_LINE_BYTES,
    VPU_ROW_LANES,
    WEIGHT_SLOTS,
)

# AtlasTarget and AtlasMath.elementwise consume the same instruction and lane parameters.
VECTOR_LOAD = 'VLOAD'
VECTOR_STORE = 'VSTORE'
BF16_RELU = {'instruction': 'VRELU', 'operation': 'relu', 'dtype': 'bf16.raw',
             'load': VECTOR_LOAD, 'store': VECTOR_STORE,
             'clear_if_set': 0x8000, 'tile': [TILE, VPU_ROW_LANES]}

TILE_MNK = [TILE, TILE, TILE]
WEIGHT = {'field': 'weight_slot', 'selector': 'weight_slot'}
ACC = {'field': 'accumulator', 'selector': 'accumulator'}
RESULT = {'readout': {'dtype': 'bf16.raw', 'bits': 16},
          'application': {'dtype': 'fp32.raw', 'bits': 32}, 'conversion': 'lib.numerics.e4m3.widen_bf16'}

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
 'vector_bindings': [BF16_RELU],
 'mappings': {
     'mxu0_matmul': {
         'operation': 'matmul', 'tile': TILE_MNK, 'reduction': 'fp8_bf16_systolic',
         'operand_storage': 'vmem', 'result_storage': 'vmem', 'transpose_weights': True,
         'weight_slots': WEIGHT_SLOTS, 'result': RESULT,
         'stages': [
             {'role': 'load_weights', 'instruction': 'VMATPUSH_W_MXU0', 'controls': [WEIGHT]},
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
         ]}},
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
