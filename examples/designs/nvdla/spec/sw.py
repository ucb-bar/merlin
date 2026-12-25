"""NVDLA software interface: the order of register accesses that runs one layer."""

# The last block of the pipeline is launched first, so each block is ready before data reaches it.
LAUNCH_ORDER = ("SDP", "CACC", "CMAC_B", "CMAC_A", "CSC", "CDMA")


def software(cfg, parameters):
    return {
        "schema": "merlin.design.sw", "target": "nvdla", "configuration": parameters,
        "memories": {"cbuf": {"bytes": cfg.cbuf_bytes, "banks": cfg.cbuf_banks, "row_elements": cfg.cbuf_entry_bytes,
                              "format": "operand", "address_unit": {"kind": "local_row", "bytes": cfg.cbuf_entry_bytes}}},
        "address_spaces": {"csb": {"unit": "register", "bytes_per_unit": 4},
                           "dram": {"unit": "byte", "bytes_per_unit": 1}},
        "mappings": {},
        "programming": {
            "ingress": "mmio_csb", "issue_order": "in_order", "hazard_policy": "software_waits_for_layer_interrupts",
            "retirement": "interrupt_per_layer",
            "launch_order": [f"{block}_D_OP_ENABLE" for block in LAUNCH_ORDER],
            "wait_instructions": ["CDMA_READ_S_CBUF_FLUSH_STATUS", "GLB_READ_S_INTR_STATUS"],
            "register_groups": "Layer n uses group n mod 2 in every block. Hardware changes group after each layer.",
        },
        "unresolved": ["No operation is mapped to the convolution layer yet. A matrix product is a layer with 1x1 kernels.",
                       "The CBUF is divided by D_BANK. Software cannot address its entries.",
                       "Register writes only take effect on an idle register group. The ISA does not express this yet."],
    }
