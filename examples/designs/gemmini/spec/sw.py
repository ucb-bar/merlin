"""Gemmini software interface.

GemminiTarget binds the matrix mapping to RoCC commands, local memories and the
completion events a host can observe.
"""

from .nums import ACCUMULATOR_BITS, OPERAND_BITS

INDEXING = {"loops": ["m", "n", "k"], "reduce": "k", "lhs": ["m", "k"], "rhs": ["k", "n"], "out": ["m", "n"]}
RESULT = {"readout": {"dtype": "sint", "bits": ACCUMULATOR_BITS},
          "application": {"dtype": "sint", "bits": ACCUMULATOR_BITS}}


def _stage(role, instruction, payload, **controls):
    """A mapping stage. An integer control is a constant; a string names an operand the compiler selects."""
    return {
        "role": role, "instruction": instruction,
        "controls": [
            {"field": field, "payload": payload, "register": "rs2",
             **({"constant": value} if type(value) is int else {"selector": value})}
            for field, value in controls.items()
        ],
    }


class GemminiTarget:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tile = (cfg.mesh_dim,) * 3       # logical M, N, K
        self.scratchpad_row_bytes = cfg.mesh_dim * OPERAND_BITS // 8
        self.accumulator_row_bytes = cfg.mesh_dim * ACCUMULATOR_BITS // 8

    def stages(self):
        compute = {"b_row": self.cfg.scratchpad_rows - 1, "b_garbage": 1, "b_read_full": 1,
                   "b_accumulate": 1, "b_is_accumulator": 1}
        return [
            _stage("load_weights", "PRELOAD", "preload", destination_accumulate="accumulate_destination",
                   destination_is_accumulator=1),
            _stage("first_product", "COMPUTE_PRELOADED", "compute", **compute),
            _stage("next_product", "COMPUTE_PRELOADED", "compute", **compute),
            _stage("readout", "MVOUT", "mvout", source_is_accumulator=1, source_read_full=1),
        ]

    def software(self, parameters):
        cfg = self.cfg
        return {
            "schema": "merlin.design.sw", "target": "gemmini", "configuration": parameters,
            "memories": {
                "scratchpad": {"bytes": cfg.scratchpad_bytes, "banks": cfg.scratchpad_banks,
                               "row_elements": cfg.mesh_dim, "format": "operand",
                               "address_unit": {"kind": "local_row", "bytes": self.scratchpad_row_bytes}},
                "accumulator": {"bytes": cfg.accumulator_bytes, "banks": cfg.accumulator_banks,
                                "row_elements": cfg.mesh_dim, "format": "accumulator",
                                "address_unit": {"kind": "local_row", "bytes": self.accumulator_row_bytes}},
            },
            "address_spaces": {"host": {"unit": "byte", "bytes_per_unit": 1},
                               "scratchpad": {"unit": "local_row", "bytes_per_unit": self.scratchpad_row_bytes},
                               "accumulator": {"unit": "local_row", "bytes_per_unit": self.accumulator_row_bytes}},
            "mappings": {"matmul": {
                "operation": "matmul", "tile": list(self.tile), "reduction": "raw_i8", "indexing": INDEXING,
                "retained_inputs": ["rhs"], "operand_storage": "scratchpad", "result_storage": "accumulator",
                "stages": self.stages(), "transpose_weights": False, "weight_slots": 1, "result": RESULT,
            }},
            # Each binding names [instruction, form, register, field] and an optional constant.
            "readout_bindings": {"matmul": {
                "raw": {"bias_preload": ["MVIN", "move_in", "rs2", "destination_is_accumulator", 1],
                        "control": ["MVOUT", "mvout", "rs2", "source_read_full", 1]},
                "scaled": {"relu_after_narrow": ["CONFIG", "store", "rs1", "activation", 1],
                           "control": ["MVOUT", "mvout", "rs2", "source_read_full", 0],
                           "scale": ["CONFIG", "store", "rs2", "accumulator_scale_bits"],
                           "scale_columns": cfg.mesh_dim},
            }},
            "programming": {
                "ingress": "rocc_ready_valid", "issue_order": "dependency_ready_per_queue",
                "hazard_policy": "hardware_reservation_station", "retirement": "reservation_tag_completion",
                "wait_instructions": [],
                "completion": {
                    "buffers": "platform_host_visibility",
                    "result_ready": {"unresolved": {
                        "subject": "machine_binding",
                        "reason": "Bind the final host memory write and its visibility to the software "
                                  "completion event."}},
                    "engine": {"region": "issue.retire", "load": "local rows written",
                               "store": "local rows dispatched"},
                },
            },
            "unresolved": ["Bind the platform host-memory visibility event before claiming completed device "
                           "execution."],
        }
