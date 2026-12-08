"""Selected configuration, derived geometry and source parameter domains.

A selected snapshot, not a hardware elaborator. Changing it requires regenerating
and checking the instruction catalog, whose configuration digest is fixed.
"""

REVISION = '0079c0541111197741a231c002e3843fa6f545b2'
PROFILE = 'atlas-native-default-0079c054'
TILE = 32
LAST_TILE_ROW = TILE - 1
MREGS = 64
MREG_INDEX_MASK = MREGS - 1
MREG_BANKS = 32
MREG_BANK_ROWS = MREGS // MREG_BANKS * TILE
MREG_ROW_BYTES = TILE
MREG_PAIR_SIZE = 2
BF16_LANES_PER_MREG_ROW = TILE // MREG_PAIR_SIZE
BF16_TILE_BEATS = TILE * MREG_PAIR_SIZE
VMEM_BANKS = 6
VMEM_BANK_BYTES = 256 * 1024
VMEM_LINE_BYTES = MREG_ROW_BYTES
VMEM_LINES_PER_BANK = VMEM_BANK_BYTES // VMEM_LINE_BYTES
VMEM_LINES = VMEM_BANKS * VMEM_LINES_PER_BANK
VMEM_BYTES = VMEM_LINES * VMEM_LINE_BYTES
VMEM_BANK_BITS = max(1, (VMEM_BANKS - 1).bit_length())
VMEM_ROW_BITS = (VMEM_LINES_PER_BANK - 1).bit_length()
VMEM_LINE_ADDRESS_BITS = (VMEM_LINES - 1).bit_length()
VMEM_BYTE_ADDRESS_BITS = (VMEM_BYTES - 1).bit_length()
VMEM_LINE_MASK = (1 << VMEM_LINE_ADDRESS_BITS) - 1
VMEM_BYTE_MASK = (1 << VMEM_BYTE_ADDRESS_BITS) - 1
IMEM_BASE = 0x00020000
IMEM_BYTES = 128 * 1024
CSR_BASE = 0x00040000
CSR_BYTES = 0x1000
CSR_IMPLEMENTED_BYTES = 32
VMEM_BASE = 0x20000000
DMA_CHANNELS = 8
DMA_BEAT_BYTES = VMEM_LINE_BYTES
DMA_INFLIGHT = 64
PE_ROWS_PER_STAGE = 1
DMA_MAX_BYTES = 4096
DMA_SOURCE_BITS = (DMA_INFLIGHT - 1).bit_length()
DMA_SOURCE_IDS = 1 << DMA_SOURCE_BITS
DMA_LINK_SOURCE_IDS = DMA_INFLIGHT
VPU_LANES = BF16_LANES_PER_MREG_ROW
VPU_ROW_LANES = 2 * VPU_LANES
WEIGHT_SLOTS = 2
ACCUMULATORS = 2
SYSTOLIC_TRACKERS = 3
INNER_PRODUCT_TRACKERS = 2
INNER_PRODUCT_CUTS = (1,)

assert VMEM_BANKS >= 1 and VMEM_BANK_BYTES >= VMEM_LINE_BYTES
assert VMEM_BANK_BYTES & (VMEM_BANK_BYTES - 1) == 0
assert DMA_SOURCE_IDS == DMA_LINK_SOURCE_IDS

CONFIG = {
    'schema': 'merlin.design.config',
    'target': 'atlas',
    'parameters': {
        'tile': TILE,
        'mreg_banks': MREG_BANKS,
        'vmem_banks': VMEM_BANKS,
        'vmem_bank_bytes': VMEM_BANK_BYTES,
        'vmem_line_bytes': VMEM_LINE_BYTES,
        'imem_bytes': IMEM_BYTES,
        'dma_channels': DMA_CHANNELS,
        'dma_inflight': DMA_INFLIGHT,
        'pe_rows_per_stage': PE_ROWS_PER_STAGE,
        'peripheral_bytes': 8,
        'system_bytes': 32,
        'system_max_transfer_bytes': 4096,
        'peripheral_block_bytes': 64,
        'host_source_bits': 4,
        'address_bits': 64,
        'peripheral_clock': 'core',
        'system_clock': 'core',
        'monitors': True,
        'inner_product_cuts': INNER_PRODUCT_CUTS,
    },
    'constants': {
        'REVISION': REVISION,
        'PROFILE': PROFILE,
        'TILE': TILE,
        'LAST_TILE_ROW': LAST_TILE_ROW,
        'MREGS': MREGS,
        'MREG_INDEX_MASK': MREG_INDEX_MASK,
        'MREG_BANKS': MREG_BANKS,
        'MREG_BANK_ROWS': MREG_BANK_ROWS,
        'MREG_ROW_BYTES': MREG_ROW_BYTES,
        'MREG_PAIR_SIZE': MREG_PAIR_SIZE,
        'BF16_LANES_PER_MREG_ROW': BF16_LANES_PER_MREG_ROW,
        'BF16_TILE_BEATS': BF16_TILE_BEATS,
        'VMEM_BANKS': VMEM_BANKS,
        'VMEM_BANK_BYTES': VMEM_BANK_BYTES,
        'VMEM_LINE_BYTES': VMEM_LINE_BYTES,
        'VMEM_LINES_PER_BANK': VMEM_LINES_PER_BANK,
        'VMEM_LINES': VMEM_LINES,
        'VMEM_BYTES': VMEM_BYTES,
        'VMEM_BANK_BITS': VMEM_BANK_BITS,
        'VMEM_ROW_BITS': VMEM_ROW_BITS,
        'VMEM_LINE_ADDRESS_BITS': VMEM_LINE_ADDRESS_BITS,
        'VMEM_BYTE_ADDRESS_BITS': VMEM_BYTE_ADDRESS_BITS,
        'VMEM_LINE_MASK': VMEM_LINE_MASK,
        'VMEM_BYTE_MASK': VMEM_BYTE_MASK,
        'IMEM_BASE': IMEM_BASE,
        'IMEM_BYTES': IMEM_BYTES,
        'CSR_BASE': CSR_BASE,
        'CSR_BYTES': CSR_BYTES,
        'CSR_IMPLEMENTED_BYTES': CSR_IMPLEMENTED_BYTES,
        'VMEM_BASE': VMEM_BASE,
        'DMA_CHANNELS': DMA_CHANNELS,
        'DMA_BEAT_BYTES': DMA_BEAT_BYTES,
        'DMA_INFLIGHT': DMA_INFLIGHT,
        'PE_ROWS_PER_STAGE': PE_ROWS_PER_STAGE,
        'DMA_MAX_BYTES': DMA_MAX_BYTES,
        'DMA_SOURCE_BITS': DMA_SOURCE_BITS,
        'DMA_SOURCE_IDS': DMA_SOURCE_IDS,
        'DMA_LINK_SOURCE_IDS': DMA_LINK_SOURCE_IDS,
        'VPU_LANES': VPU_LANES,
        'VPU_ROW_LANES': VPU_ROW_LANES,
        'WEIGHT_SLOTS': WEIGHT_SLOTS,
        'ACCUMULATORS': ACCUMULATORS,
        'SYSTOLIC_TRACKERS': SYSTOLIC_TRACKERS,
        'INNER_PRODUCT_TRACKERS': INNER_PRODUCT_TRACKERS,
        'INNER_PRODUCT_CUTS': INNER_PRODUCT_CUTS,
    },
    'domains': {
        'tile': {
            'role': 'architectural',
            'values': [16, 32],
        },
        'mreg_banks': {
            'role': 'microarchitectural',
            'values': [32, 64],
        },
        'inner_product_cuts': {
            'role': 'microarchitectural',
            'values': [],
        },
        'vmem_line_bytes': {
            'role': 'derived',
            'values': [],
        },
    },
    'unresolved': ['Instruction field widths describe this selected snapshot. Regenerate and qualify the catalog before selecting another configuration.'],
}
