"""Atlas software interface.

AtlasTarget binds software-visible operations to ISA instructions, arithmetic
and register-use rules.
"""

from dataclasses import dataclass

from .nums import BF16_READOUT, BF16_SIGN

# Keep the portable conversion and completion identifiers stable for previously captured programs.
WEIGHT = {"field": "weight_slot", "selector": "weight_slot"}
ACC = {"field": "accumulator", "selector": "accumulator"}
RESULT = {"readout": {"dtype": "bf16.raw", "bits": 16},
          "application": {"dtype": "fp32.raw", "bits": 32}, "conversion": "lib.numerics.e4m3.widen_bf16"}


@dataclass(frozen=True)
class MatrixCapability:
    """One matrix unit and the instructions that compute a tile product on it."""
    unit: str
    reduction: str
    seeded: bool  # accepts a BF16 partial sum before its first product

    def stages(self):
        unit = self.unit
        return [
            {"role": "load_weights", "instruction": f"VMATPUSH_W_{unit}", "controls": [WEIGHT]},
            *([{"role": "load_seed", "instruction": f"VMATPUSH_ABF16_{unit}", "controls": [ACC]}] if self.seeded else []),
            {"role": "first_product", "instruction": f"VMATMUL_{unit}", "controls": [WEIGHT, ACC]},
            {"role": "next_product", "instruction": f"VMATMUL_ACC_{unit}", "controls": [WEIGHT, ACC]},
            {"role": "readout", "instruction": f"VMATPOP_BF16_{unit}", "controls": [ACC]},
        ]

    def mapping(self, tile, weight_slots):
        return {
            "operation": "matmul", "tile": list(tile), "reduction": self.reduction,
            "operand_storage": "vmem", "result_storage": "vmem", "transpose_weights": True,
            "weight_slots": weight_slots, "result": RESULT, "stages": self.stages(),
        }


class AtlasTarget:
    def __init__(self, cfg, vector_operations):
        self.cfg = cfg
        self.tile = (cfg.tile,) * 3           # logical M, N, K
        self.dot = (MatrixCapability("MXU0", "fp8_bf16_systolic", seeded=False),  # rounds at every PE
                    MatrixCapability("MXU1", "anchored_dot", seeded=True))       # rounds once per instruction
        self.vector = {operation: name for name, operation in vector_operations.items()}
        self.wait_instructions = ("DELAY", "DMA_WAIT_ANY")  # DMA_WAIT_ANY waits only for the selected channel

    def vector_binding(self, operation, instruction):
        cfg = self.cfg
        binding = {
            "instruction": instruction, "operation": operation, "dtype": "bf16.raw",
            "load": "VLOAD", "store": "VSTORE", "tile": [cfg.tile, 2 * cfg.bf16_lanes],
        }
        if operation == "relu":
            return {**binding, "clear_if_set": BF16_SIGN}
        return {
            **binding, "compute": "fp32", "rounding": "rne", "readout": BF16_READOUT[operation],
            "columns_per_register": cfg.bf16_lanes, "register_count": cfg.matrix_registers,
        }

    def software(self, parameters):
        cfg = self.cfg
        return {
            "schema": "merlin.design.sw", "target": "atlas", "configuration": parameters,
            "memories": {"vmem": {"bytes": cfg.vmem_bytes, "banks": cfg.vmem_banks,
                                  "row_elements": cfg.vmem_line_bytes, "format": "operand",
                                  "address_unit": {"kind": "word", "bytes": 4}}},
            "address_spaces": {"host": {"unit": "byte", "bytes_per_unit": 1},
                               "instruction": {"unit": "word", "bytes_per_unit": 4},
                               "scalar": {"unit": "byte", "bytes_per_unit": 1},
                               "vmem_word": {"unit": "word", "bytes_per_unit": 4},
                               "vector": {"unit": "line", "bytes_per_unit": cfg.vmem_line_bytes}},
            "vector_bindings": [self.vector_binding(op, self.vector[op])
                                for op in ("relu", *BF16_READOUT) if op in self.vector],
            "mappings": {f"{dot.unit.lower()}_matmul": dot.mapping(self.tile, cfg.weight_slots) for dot in self.dot},
            "programming": {
                "ingress": "host_run_csr", "issue_order": "in_order", "hazard_policy": "software_scheduled",
                "retirement": "scalar_issue_with_asynchronous_engine_completion",
                "wait_instructions": list(self.wait_instructions),
                "completion": {
                    "buffers": "tagged_dma_retirement",
                    "result_ready": {"region": "examples.designs.atlas.spec.block.dma.DMA.transfer"},
                    "scalar_halt": {"byte_offset": 8, "mask": 1,
                                    "read": "examples.designs.atlas.spec.block.host.AtlasHost.csr_read"},
                    "visibility": {"unresolved": {
                        "subject": "platform_memory_contract",
                        "reason": "Bind the DRAM aperture, cache visibility and bus response guarantees or error "
                                  "recovery. Drain DMA before reset or isolate all pre-reset responses, including "
                                  "on the reset edge."}},
                },
            },
            "unresolved": [("MREG allocation, register-pair layout and software dependency obligations are not yet "
                           "modeled by the public allocation check."),
                           "Bind platform memory visibility before claiming completed device execution."],
        }
