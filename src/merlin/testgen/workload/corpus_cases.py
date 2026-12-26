"""Build the corpus from declared workloads."""
from merlin.contracts.providers import corpus_builder


def build(design, destination, **options):
    return corpus_builder(design.name)(design, destination, **options)


def build_attention(design, destination, *, matrix, workloads, mxq):
    """Export the declared Q, K and V tensors using their signed or BF16 reference."""
    from .applications import export_application
    from .fixtures import attention_application

    if matrix is not None:
        raise ValueError("attention takes its geometry from the application")
    applications = {}
    for workload in workloads:
        phase, = workload["phases"]
        applications[workload["id"]] = export_application(
            design, destination / "applications" / workload["id"], phase, *attention_application(workload),
        )
    return {"applications": applications}
