"""Selected configuration, derived geometry and source parameter domains.

A selected snapshot, not a hardware elaborator. Changing it requires regenerating
and checking the instruction catalog, whose configuration digest is fixed.
"""

PROFILE = 'gemmini-int8-local'
PLATFORM = 'firesim_gemmini_rocket_u250_30mhz'
XLEN = 64
ROCC_OPCODE = 123
DMA_MAX_BYTES = 64
DMA_ADDRESS_BITS = 40
DMA_BEAT_BYTES = 16
LOAD_QUEUE_DEPTH = 8
EXECUTE_QUEUE_DEPTH = 8
STORE_QUEUE_DEPTH = 2
LOAD_RESERVATION_ENTRIES = 8
STORE_RESERVATION_ENTRIES = 4
EXECUTE_RESERVATION_ENTRIES = 16
RESERVATION_TAG_BITS = 2 + (max(LOAD_RESERVATION_ENTRIES, STORE_RESERVATION_ENTRIES, EXECUTE_RESERVATION_ENTRIES) - 1).bit_length()
COUNTERS = 8
HAS_EXTERNAL_SCRATCHPAD_WRITER = False
MESH_DIM = 16
MESH_COLUMN_BITS = (MESH_DIM - 1).bit_length()
POOL_PARAMETER_BITS = 2
MAX_POOL_WINDOW = (1 << POOL_PARAMETER_BITS) - 1
SCRATCHPAD_BYTES = 256 * 1024
ACCUMULATOR_BYTES = 64 * 1024
SCRATCHPAD_BANKS = 4
ACCUMULATOR_BANKS = 2
SCRATCHPAD_BANK_ROWS = SCRATCHPAD_BYTES // (SCRATCHPAD_BANKS * MESH_DIM)
ACCUMULATOR_BANK_ROWS = ACCUMULATOR_BYTES // (ACCUMULATOR_BANKS * MESH_DIM * 4)
SCRATCHPAD_ROWS = SCRATCHPAD_BANKS * SCRATCHPAD_BANK_ROWS
ACCUMULATOR_ROWS = ACCUMULATOR_BANKS * ACCUMULATOR_BANK_ROWS
SCRATCHPAD_ADDRESS_BITS = (SCRATCHPAD_ROWS - 1).bit_length()
ACCUMULATOR_ADDRESS_BITS = (ACCUMULATOR_ROWS - 1).bit_length()

assert SCRATCHPAD_BYTES == SCRATCHPAD_BANK_ROWS * SCRATCHPAD_BANKS * MESH_DIM
assert ACCUMULATOR_BYTES == ACCUMULATOR_BANK_ROWS * ACCUMULATOR_BANKS * MESH_DIM * 4

CONFIG = {
    'schema': 'merlin.design.config',
    'target': 'gemmini',
    'parameters': {
        'mesh_dim': MESH_DIM,
        'scratchpad_banks': SCRATCHPAD_BANKS,
        'scratchpad_bank_rows': SCRATCHPAD_BANK_ROWS,
        'accumulator_banks': ACCUMULATOR_BANKS,
        'accumulator_bank_rows': ACCUMULATOR_BANK_ROWS,
    },
    'constants': {
        'PROFILE': PROFILE,
        'PLATFORM': PLATFORM,
        'XLEN': XLEN,
        'ROCC_OPCODE': ROCC_OPCODE,
        'DMA_MAX_BYTES': DMA_MAX_BYTES,
        'DMA_ADDRESS_BITS': DMA_ADDRESS_BITS,
        'DMA_BEAT_BYTES': DMA_BEAT_BYTES,
        'LOAD_QUEUE_DEPTH': LOAD_QUEUE_DEPTH,
        'EXECUTE_QUEUE_DEPTH': EXECUTE_QUEUE_DEPTH,
        'STORE_QUEUE_DEPTH': STORE_QUEUE_DEPTH,
        'LOAD_RESERVATION_ENTRIES': LOAD_RESERVATION_ENTRIES,
        'STORE_RESERVATION_ENTRIES': STORE_RESERVATION_ENTRIES,
        'EXECUTE_RESERVATION_ENTRIES': EXECUTE_RESERVATION_ENTRIES,
        'RESERVATION_TAG_BITS': RESERVATION_TAG_BITS,
        'COUNTERS': COUNTERS,
        'HAS_EXTERNAL_SCRATCHPAD_WRITER': HAS_EXTERNAL_SCRATCHPAD_WRITER,
        'MESH_DIM': MESH_DIM,
        'MESH_COLUMN_BITS': MESH_COLUMN_BITS,
        'POOL_PARAMETER_BITS': POOL_PARAMETER_BITS,
        'MAX_POOL_WINDOW': MAX_POOL_WINDOW,
        'SCRATCHPAD_BYTES': SCRATCHPAD_BYTES,
        'ACCUMULATOR_BYTES': ACCUMULATOR_BYTES,
        'SCRATCHPAD_BANKS': SCRATCHPAD_BANKS,
        'ACCUMULATOR_BANKS': ACCUMULATOR_BANKS,
        'SCRATCHPAD_BANK_ROWS': SCRATCHPAD_BANK_ROWS,
        'ACCUMULATOR_BANK_ROWS': ACCUMULATOR_BANK_ROWS,
        'SCRATCHPAD_ROWS': SCRATCHPAD_ROWS,
        'ACCUMULATOR_ROWS': ACCUMULATOR_ROWS,
        'SCRATCHPAD_ADDRESS_BITS': SCRATCHPAD_ADDRESS_BITS,
        'ACCUMULATOR_ADDRESS_BITS': ACCUMULATOR_ADDRESS_BITS,
    },
    'domains': {
        'mesh_dim': {
            'role': 'architectural',
            'values': [8, 16],
        },
        'scratchpad_bank_rows': {
            'role': 'derived',
            'values': [],
        },
        'accumulator_bank_rows': {
            'role': 'derived',
            'values': [],
        },
    },
    'unresolved': ['Instruction field widths describe this selected snapshot. Regenerate and qualify the catalog before selecting another configuration.'],
}
