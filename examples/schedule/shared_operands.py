"""Run with python examples/schedule/shared_operands.py from an installed Merlin checkout."""
from merlin.compiler.schedule.operand_reuse import plan_operand_reuse, shared_rhs_heads
from merlin.compiler.schedule.slice_sizes import uniform_slice_elements

if __name__ == "__main__":
    # Two matrices share four immutable 1 KiB tiles. The target still verifies allocation.
    reuse = plan_operand_reuse(tile_count=4, tile_bytes=1024, consumers=2, capacity_bytes=8192, max_tiles=8)
    print(f"Repeated reads avoided: {reuse.avoided_read_bytes} bytes")
    print(f"Heads per tile: {shared_rhs_heads(8, rows=4, row_capacity=32)}")
    print(f"Panels per slice: {uniform_slice_elements(60, capacity=24)}")
    from merlin.compiler.schedule.operand_reuse import can_forward_private_ports
    seeds = [(4096, 2048, "bf16.column-halves")]
    assert can_forward_private_ports(seeds, seeds, intervening_writes=[(0, 4096)])
    from xdsl.ir.affine import AffineExpr, AffineMap
    from merlin.compiler.schedule.dense_reads import repeated_dense_read_period
    dim = AffineExpr.dimension
    read = AffineMap(4, 0, (dim(0), dim(2), dim(3)))
    assert repeated_dense_read_period((4, 32, 64), (4, 8, 32, 64), read, group_rank=1) == 2048
