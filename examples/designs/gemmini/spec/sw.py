"""Merlin target declarations. The RoCC entry accepts an instruction word and host register values."""

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping, Protocol

from merlin.contracts.isa import decode, decode_payload, encode_payload

from .nums import ACCUMULATOR_BITS, OPERAND_BITS, GemminiNumerics


class _Architecture(Protocol):
    """The system and storage used by the software view."""

    @property
    def system(self) -> Any: ...

    @property
    def storage(self) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class RoCCCommand:
    instruction: dict
    rs1: int
    rs2: int

    @property
    def mnemonic(self):
        return self.instruction["id"]


def command(catalog, mnemonic, *, form=None, rs1=None, rs2=None):
    instruction = next((row for row in catalog if row["id"] == mnemonic), None)
    if instruction is None:
        raise ValueError(f"unknown Gemmini instruction {mnemonic!r}")
    forms = instruction["payloads"]
    if form is None and len(forms) != 1:
        raise ValueError(f"{mnemonic} requires a payload form")
    payload = next((row for row in forms if row["name"] == form), None) if form else forms[0]
    if payload is None:
        raise ValueError(f"{mnemonic}: unknown form {form!r}")
    if payload.get("availability") in ("disabled", "reserved", "unresolved"):
        raise ValueError(f"{mnemonic}: {payload.get('requirement') or payload['availability']}")
    supplied = {name: value for name, value in (("rs1", rs1), ("rs2", rs2)) if value is not None}
    operands = {}
    for register in payload["registers"]:
        name = register["register"]
        values = {field["name"]: 0 for field in register["fields"]}
        selector = payload.get("selector")
        if selector and selector["register"] == name:
            values.pop(selector["field"])
        operands[name] = values | supplied.pop(name, {})
    if supplied:
        raise ValueError(f"{mnemonic} does not consume {', '.join(supplied)}")
    values = encode_payload(instruction, payload["name"], operands)
    return RoCCCommand(instruction, values.get("rs1", 0), values.get("rs2", 0))


def decode_command(catalog, word, rs1, rs2):
    mnemonic, _ = decode(catalog, word)
    instruction = next(row for row in catalog if row["id"] == mnemonic)
    return mnemonic, decode_payload(instruction, {"rs1": rs1, "rs2": rs2})


@dataclass(frozen=True)
class GemminiSoftware:
    architecture: _Architecture
    isa: list[dict]
    numerics: GemminiNumerics

    @property
    def decode(self):
        return partial(decode_command, self.isa)

    @property
    def operands(self):
        return partial(command, self.isa)

    @property
    def host_entry(self):
        return self.architecture.system.run_host

    @property
    def decoded_operations(self):
        """Direct engine entry points for callers that already have row transfers or waves."""
        s = self.architecture.system
        return {"row_transfer": s.move, "mesh_waves": s.compute, "loop_waves": s.unroll}

    @property
    def constraints(self):
        sp, acc = (self.architecture.storage[k] for k in ("scratchpad", "accumulator"))
        return {"scratchpad_rows": sp.banks * sp.depth, "accumulator_rows": acc.banks * acc.depth,
                "scratchpad_row_bytes": sp.data_bits // 8, "accumulator_row_bytes": acc.data_bits // 8,
                "host_address_unit": "byte", "local_address_unit": "row",
                "move_out": "source rows use the configured conversion, pooling and host byte stride",
                "mesh_writeback": "masked scratchpad bytes or accumulator lanes, with optional accumulation",
                "loop_input": "encoded loop configuration followed by LOOP_WS or LOOP_CONV_WS",
                "load_completion": "local rows written", "store_completion": "local rows dispatched"}

    @property
    def semantics(self):
        """Match weight-stationary dot against the 20-bit wrapping recurrence for this mesh."""
        return {"weight_stationary_dot": self.numerics.dot, "pe_mac": self.numerics.mac,
                "output_stationary_readout": self.numerics.shifted_cell_output}


def _stage(role, instruction, payload, **controls):
    return {
        "role": role, "instruction": instruction,
        "controls": [
            {"field": field, "payload": payload, "register": "rs2",
             **({"constant": value} if type(value) is int else {"selector": value})}
            for field, value in controls.items()
        ],
    }


def software(cfg, parameters):
    scratchpad_row_bytes = cfg.mesh_dim * OPERAND_BITS // 8
    accumulator_row_bytes = cfg.mesh_dim * ACCUMULATOR_BITS // 8
    compute = {
        "b_row": cfg.scratchpad_rows - 1, "b_garbage": 1, "b_read_full": 1,
        "b_accumulate": 1, "b_is_accumulator": 1,
    }
    stages = [
        _stage("load_weights", "PRELOAD", "preload", destination_accumulate="accumulate_destination",
               destination_is_accumulator=1),
        _stage("first_product", "COMPUTE_PRELOADED", "compute", **compute),
        _stage("next_product", "COMPUTE_PRELOADED", "compute", **compute),
        _stage("readout", "MVOUT", "mvout", source_is_accumulator=1, source_read_full=1),
    ]
    return {'schema': 'merlin.design.sw',
         'target': 'gemmini',
         'configuration': parameters,
         'memories': {'scratchpad': {'bytes': cfg.scratchpad_bytes,
                                     'banks': cfg.scratchpad_banks,
                                     'row_elements': cfg.mesh_dim,
                                     'format': 'operand',
                                     'address_unit': {'kind': 'local_row', 'bytes': scratchpad_row_bytes}},
                      'accumulator': {'bytes': cfg.accumulator_bytes,
                                      'banks': cfg.accumulator_banks,
                                      'row_elements': cfg.mesh_dim,
                                      'format': 'accumulator',
                                      'address_unit': {'kind': 'local_row', 'bytes': accumulator_row_bytes}}},
         'address_spaces': {'host': {'unit': 'byte', 'bytes_per_unit': 1},
                            'scratchpad': {'unit': 'local_row', 'bytes_per_unit': scratchpad_row_bytes},
                            'accumulator': {'unit': 'local_row', 'bytes_per_unit': accumulator_row_bytes}},
         'mappings': {'matmul': {'operation': 'matmul',
                                 'tile': [cfg.mesh_dim, cfg.mesh_dim, cfg.mesh_dim],
                                 'reduction': 'raw_i8',
                                 'indexing': {'loops': ['m', 'n', 'k'], 'reduce': 'k',
                                              'lhs': ['m', 'k'], 'rhs': ['k', 'n'], 'out': ['m', 'n']},
                                 'retained_inputs': ['rhs'],
                                 'operand_storage': 'scratchpad',
                                 'result_storage': 'accumulator',
                                 'stages': stages,
                                 'transpose_weights': False,
                                 'weight_slots': 1,
                                 'result': {'readout': {'dtype': 'sint', 'bits': ACCUMULATOR_BITS},
                                            'application': {'dtype': 'sint', 'bits': ACCUMULATOR_BITS}}}},
         'readout_bindings': {
             'matmul': {
                 'raw': {'bias_preload': ['MVIN', 'move_in', 'rs2', 'destination_is_accumulator', 1],
                         'control': ['MVOUT', 'mvout', 'rs2', 'source_read_full', 1]},
                 'scaled': {'relu_after_narrow': ['CONFIG', 'store', 'rs1', 'activation', 1],
                            'control': ['MVOUT', 'mvout', 'rs2', 'source_read_full', 0],
                            'scale': ['CONFIG', 'store', 'rs2', 'accumulator_scale_bits'],
                            'scale_columns': cfg.mesh_dim},
             },
         },
         'programming': {'ingress': 'rocc_ready_valid',
                         'issue_order': 'dependency_ready_per_queue',
                         'hazard_policy': 'hardware_reservation_station',
                         'retirement': 'reservation_tag_completion',
                         'wait_instructions': [],
                         'completion': {'buffers': 'platform_host_visibility',
                                        'result_ready': {'unresolved': {'subject': 'machine_binding',
                                                                        'reason': 'Bind the final host memory write '
                                                                                  'and its visibility to the '
                                                                                  'software completion event.'}},
                                        'engine': {'region': 'examples.designs.gemmini.spec.block.issue.Issue.retire',
                                                   'load': 'local rows written',
                                                   'store': 'local rows dispatched'}}},
         'unresolved': ['Bind the platform host-memory visibility event before claiming completed device execution.']}
