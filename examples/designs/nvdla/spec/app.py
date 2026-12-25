"""No workload is selected for NVDLA yet."""


def application():
    return {
        "schema": "merlin.design.app", "target": "nvdla", "matmuls": [], "workloads": [],
        "acceptance": {"kind": "exact", "scope": "INT8 layer outputs, bit for bit."},
        "unresolved": ["Select workloads once an operation is mapped to the convolution layer."],
    }
