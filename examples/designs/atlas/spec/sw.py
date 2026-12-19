"""Atlas software interface.

AtlasTarget binds software-visible operations to ISA instructions, arithmetic
and register-use rules.
"""

from dataclasses import dataclass

WEIGHT = {"field": "weight_slot", "selector": "weight_slot"}
ACC = {"field": "accumulator", "selector": "accumulator"}
RESULT = {"readout": {"dtype": "bf16.raw", "bits": 16},
          "application": {"dtype": "fp32.raw", "bits": 32}, "conversion": "widen_bf16"}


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
    def __init__(self, cfg):
        self.cfg = cfg
        self.tile = (cfg.tile,) * 3           # logical M, N, K
        self.dot = (MatrixCapability("MXU0", "fp8_bf16_systolic", seeded=False),  # rounds at every PE
                    MatrixCapability("MXU1", "anchored_dot", seeded=True))       # rounds once per instruction
        self.vector = {"relu": "VRELU", "pack_fp8": "VFP8PACK"}
        self.wait_instructions = ("DELAY", "DMA_WAIT_ANY")  # DMA_WAIT_ANY waits only for the selected channel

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
            "elementwise_mappings": {
                name: {"semantics": name, "columns": cfg.tile, "max_rows": cfg.tile, "instruction": {"id": mnemonic}}
                for name, mnemonic in self.vector.items()
            },
            "mappings": {f"{dot.unit.lower()}_matmul": dot.mapping(self.tile, cfg.weight_slots) for dot in self.dot},
            "programming": {
                "ingress": "host_run_csr", "issue_order": "in_order", "hazard_policy": "software_scheduled",
                "retirement": "scalar_issue_with_asynchronous_engine_completion",
                "wait_instructions": list(self.wait_instructions),
                "completion": {
                    "buffers": "tagged_dma_retirement",
                    "result_ready": {"region": "dma.transfer"},
                    "scalar_halt": {"byte_offset": 8, "mask": 1,
                                    "read": "host.csr_read"},
                    "visibility": {"unresolved": {
                        "subject": "platform_memory_contract",
                        "reason": "Bind the DRAM aperture, cache visibility and bus response guarantees or error "
                                  "recovery. Drain DMA before reset or isolate all pre-reset responses, including "
                                  "on the reset edge."}},
                },
            },
            "unresolved": ["MREG allocation, register-pair layout and software dependency obligations are not yet "
                           "modeled by the public allocation check.",
                           "Bind platform memory visibility before claiming completed device execution."],
        }
