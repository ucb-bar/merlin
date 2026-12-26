"""No model is selected for NVDLA yet."""


def application():
    return {
        "schema": "merlin.design.app", "target": "nvdla", "matmuls": [], "workloads": [],
        "acceptance": {"kind": "exact", "scope": "INT8 results, bit for bit."},
        "unresolved": ["Select workloads once a compiler for the operations exists."],
    }
