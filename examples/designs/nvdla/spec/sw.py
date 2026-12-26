"""How a program drives nv_small: which registers launch a layer, and what it waits for."""

DONE = {"SDP": "sdp_done_status", "PDP": "pdp_done_status", "CDP": "cdp_done_status"}


def software(cfg, parameters):
    return {
        "schema": "merlin.design.sw", "target": "nvdla", "configuration": parameters,
        "memories": {"cbuf": {"bytes": cfg.cbuf_bytes, "banks": cfg.cbuf_banks, "row_elements": cfg.cbuf_entry_bytes,
                              "format": "int8", "address_unit": {"kind": "local_row", "bytes": cfg.cbuf_entry_bytes}}},
        "address_spaces": {"csb": {"unit": "register", "bytes_per_unit": 4}, "host": {"unit": "byte", "bytes_per_unit": 1}},
        "mappings": {},
        "programming": {
            "ingress": "mmio_csb", "issue_order": "in_order", "hazard_policy": "software_waits_for_layers",
            "wait_instructions": ["CDMA_READ_S_CBUF_FLUSH_STATUS", "GLB_READ_S_INTR_STATUS"],
            "before_the_first_launch": "Wait for CDMA_READ_S_CBUF_FLUSH_STATUS.flush_done.",
            "register_groups": "A layer can be configured and launched while the one before it runs. It cannot be configured while the "
                               "layer before that one runs, since both use the same register group: wait for its bit first.",
            "completion": {
                "bit": {block: f"GLB_READ_S_INTR_STATUS.{bit}<group>" for block, bit in DONE.items()},
                "rule": "The output of a layer is in memory when the bit of its last block and register group is set: SDP for a "
                        "convolution. GLB_S_INTR_STATUS clears a bit with a 1, which a program does before it waits for the next layer "
                        "of the group.",
                "data": "A layer that reads what another one writes is launched after the bit of that one is set."},
        },
        "unresolved": ["The hardware divides the CBUF by D_BANK. Software cannot address its entries."],
    }
