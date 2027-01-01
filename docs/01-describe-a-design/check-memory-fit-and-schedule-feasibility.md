# Check memory fit and schedule feasibility

After this page you can ask whether **rows fit in a memory**, whether a schedule is feasible and whether a command has completed.

## Fit rows in a memory

A memory with free rows can still have no free span long enough. From [`test_spec_dsl.py`](../../tests/unit/contracts/test_spec_dsl.py):

```python
    memory = Memory("local", 128, 16, 16, "byte", banks=2, bank_mapping="contiguous_rows")
    layout = memory.layout()
    assert list(layout.starts(4, live=[range(0, 4)])) == [4]
    assert not list(layout.starts(4, live=[range(2, 6)]))
```

Both live sets leave four of eight rows free. Only the first leaves them contiguous.

## Check a schedule

`place` takes issues with their start cycles and checks them against resources and buffers. From [`test_behavior.py`](../../tests/unit/contracts/test_behavior.py):

```python
    units = [Resource("bus"), Resource("compute")]
    a = Issue("a", "bus", 0, 1, 3, uses=("data",))
    b = Issue("b", "bus", 1, 1, 2)
    d = Issue("d", "compute", 3, 1, 4, after=("a",), uses=("data",))
    layout = place({"ram": RowLayout(4)}, units, [a, b, d], [Buffer("data", "ram", 4)])
    assert layout.lifetimes["data"] == range(4)
```

The three numbers are start, cycles on the resource and completion. Starting `b` at cycle 0 is refused because the bus is busy, and starting `d` at cycle 2 because `a` has not completed.

A buffer stays live from the first issue that uses it to the last completion. `place` raises `ValueError` when the schedule cannot work and `TimeoutError` when its search **budget** runs out. `load_target(spec).place(issues, buffers)` checks against a design.

## Tell when a command has finished

A free queue entry tells you a command can be admitted, not that an earlier one finished writing. For a unit that retires on accepted output transfers, replay the acceptances. From [`test_serial_probes.py`](../../tests/unit/contracts/test_serial_probes.py):

```python
    pool = WritebackPool("out", 3, (_output("SEND", "stream"),), (2, 7))
    pools = {pool.name: pool.record()}
    trace = CompletionTrace(pools)
    trace.issue("a", "SEND")
    assert not trace.accept("a", 0, 2)
    assert trace.accept("a", 1, 7)
```

`_output` is the test's helper that declares one instruction with one output tile. `SEND` writes two outputs, of two and seven transfers. `accept` returns true only when the last one arrives.

Next: [Indexed equations](../02-indexed-equations/README.md)
