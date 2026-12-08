"""Selected configuration, derived geometry and source parameter domains.

A selected snapshot, not a hardware elaborator. Changing it requires regenerating
and checking the instruction catalog, whose configuration digest is fixed.
The source defines these values in Mesh and sys.build rather than config.py.
"""

MESH_DIM = 16
XLEN = 64
ROCC_OPCODE = 123
SCALE_BLOCK = 32
SCRATCHPAD_BYTES = (128 if MESH_DIM == 4 else 256) * 1024
SCRATCHPAD_BANKS = 4
SCRATCHPAD_ROWS = SCRATCHPAD_BYTES // MESH_DIM
SCRATCHPAD_BANK_BYTES = SCRATCHPAD_BYTES // SCRATCHPAD_BANKS
SCRATCHPAD_ADDRESS_BITS = (SCRATCHPAD_ROWS - 1).bit_length()
ROW_ADDRESS_BITS = max(14, SCRATCHPAD_ADDRESS_BITS)
ACCUMULATOR_BYTES = 65536
ACCUMULATOR_ROWS = ACCUMULATOR_BYTES // (8 * MESH_DIM)
ACCUMULATOR_ROW_BYTES = 8 * MESH_DIM
BF16_RESULTS_PER_ROW = 4 * MESH_DIM
VECTOR_LANES = MESH_DIM // 2
CODEBOOK_TABLES = 0 if MESH_DIM == 32 else 64
CODEBOOKS_PER_HALF = CODEBOOK_TABLES // 2
MIXED_PRODUCTS = MESH_DIM != 32
SIGNIFICAND_FRAGMENT_BITS = 3 if MIXED_PRODUCTS else 2

PROJECTION = 'fp8'
MODEL = 'tiny'

assert SCRATCHPAD_BYTES == SCRATCHPAD_ROWS * MESH_DIM
assert ACCUMULATOR_BYTES == ACCUMULATOR_ROWS * ACCUMULATOR_ROW_BYTES

CONFIG = {
    'schema': 'merlin.design.config',
    'target': 'mx_gemmini',
    'parameters': {
        'mesh_dim': MESH_DIM,
        'projection': PROJECTION,
        'model': MODEL,
        'scale_block': SCALE_BLOCK,
        'scratchpad_rows': SCRATCHPAD_ROWS,
        'row_address_bits': ROW_ADDRESS_BITS,
        'accumulator_rows': ACCUMULATOR_ROWS,
        'decoder_schedule': {
            'rms_columns_per_sum': 512,
            'attention_key_blocks': [128, 128, 64],
        },
        'native_projection': {
            'contiguous_operands': True,
            'm_and_n_multiple': 16,
            'm_and_n_multiple_of_eight': True,
            'k_multiple': 32,
            'candidate_blocks': [512, 256, 128, 64, 32, 16, 8],
            'scale_layouts': {
                'a': '[K/32][M]',
                'b': '[K/32][N]',
            },
            'double_buffering': 'alternate half 1/2 using preceding loop count',
            'buffer_alignment': {
                'scales_and_luts_bytes': 8,
                'bf16_output_bytes': 2,
            },
            'loop_storage': {
                'scratchpad_halves': 2,
                'accumulator_halves': 2,
                'scale_elements_per_half': 4096,
                'codebook_tables_per_half': CODEBOOKS_PER_HALF,
            },
            'row_pitch_bytes': {
                'a': 'K',
                'b': 'N // elements_per_byte',
                'store': '2 * elements_per_byte * N',
            },
        },
    },
    'constants': {
        'MESH_DIM': MESH_DIM,
        'XLEN': XLEN,
        'ROCC_OPCODE': ROCC_OPCODE,
        'SCALE_BLOCK': SCALE_BLOCK,
        'SCRATCHPAD_BYTES': SCRATCHPAD_BYTES,
        'SCRATCHPAD_BANKS': SCRATCHPAD_BANKS,
        'SCRATCHPAD_ROWS': SCRATCHPAD_ROWS,
        'SCRATCHPAD_BANK_BYTES': SCRATCHPAD_BANK_BYTES,
        'ROW_ADDRESS_BITS': ROW_ADDRESS_BITS,
        'VECTOR_LANES': VECTOR_LANES,
        'SCRATCHPAD_ADDRESS_BITS': SCRATCHPAD_ADDRESS_BITS,
        'CODEBOOK_TABLES': CODEBOOK_TABLES,
        'CODEBOOKS_PER_HALF': CODEBOOKS_PER_HALF,
        'MIXED_PRODUCTS': MIXED_PRODUCTS,
        'SIGNIFICAND_FRAGMENT_BITS': SIGNIFICAND_FRAGMENT_BITS,
        'ACCUMULATOR_BYTES': ACCUMULATOR_BYTES,
        'ACCUMULATOR_ROWS': ACCUMULATOR_ROWS,
        'ACCUMULATOR_ROW_BYTES': ACCUMULATOR_ROW_BYTES,
        'BF16_RESULTS_PER_ROW': BF16_RESULTS_PER_ROW,
        'PROJECTION': PROJECTION,
        'MODEL': MODEL,
    },
    'domains': {
        'mesh_dim': {
            'role': 'architectural',
            'values': [4, 8, 16, 32],
        },
    },
    'unresolved': ['Instruction field widths describe this selected snapshot. Regenerate and qualify the catalog before selecting another configuration.'],
}
