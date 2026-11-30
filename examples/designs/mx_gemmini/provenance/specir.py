"""Project the native selected MX system into the fields of a public configuration."""

import importlib


def configuration(prefix, system):
    software = next(view for view in system.specifications if view.kind == "software")
    mesh = software.mapping.mesh
    constants = {
        "MESH_DIM": mesh.dim, "XLEN": 64, "ROCC_OPCODE": 0x7b,
        "SCALE_BLOCK": importlib.import_module(prefix + ".nums").SCALE_BLOCK,
        "SCRATCHPAD_BYTES": mesh.scratchpad_rows * mesh.dim,
        "SCRATCHPAD_BANKS": 4, "SCRATCHPAD_ROWS": mesh.scratchpad_rows,
        "SCRATCHPAD_BANK_BYTES": mesh.bank_bytes, "ROW_ADDRESS_BITS": mesh.row_bits,
        "ACCUMULATOR_BYTES": mesh.accumulator_rows * 8 * mesh.dim,
        "ACCUMULATOR_ROWS": mesh.accumulator_rows, "ACCUMULATOR_ROW_BYTES": 8 * mesh.dim,
        "BF16_RESULTS_PER_ROW": 4 * mesh.dim,
        "PROJECTION": software.mapping.projection.name,
        "MODEL": next(view for view in system.specifications if view.kind == "application").selected_decoder.name,
    }
    domains = {"mesh_dim": {"role": "architectural", "values": [4, 8, 16, 32]}}
    parameters = {key: constants[name] for key, name in (
        ("mesh_dim", "MESH_DIM"), ("projection", "PROJECTION"), ("model", "MODEL"),
        ("scale_block", "SCALE_BLOCK"), ("scratchpad_rows", "SCRATCHPAD_ROWS"),
        ("row_address_bits", "ROW_ADDRESS_BITS"), ("accumulator_rows", "ACCUMULATOR_ROWS"))}
    return constants, domains, parameters, None
