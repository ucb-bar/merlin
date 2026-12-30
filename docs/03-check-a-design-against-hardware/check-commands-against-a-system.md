# Check commands against a system

After this page you can test whether commands legal for a design are still legal for the instance a system selects.

A system can instantiate a design with less storage than the standalone design declares. Commands in range for the design can then address rows the instance does not have. `merlin design system` screens decoded packets against the selected instance. Each array below is a command header followed by its two source register values:

```sh
$ printf '%s\n' '[[2142331,536870913,32],[69251195,4096,1126037345796096]]' > "$OUT/packets.json"
$ merlin design system examples/designs/radiance/spec --gateway-packets "$OUT/packets.json" > "$OUT/system.json"
$ jq -c '.gateway | {status, examples}' "$OUT/system.json"
{"status":"out_of_range","examples":[{"command":"MVIN.mvin","direction":"write","index":1,
 "limit":8192,"rows":[0,8196],"store":"scratchpad"}]}
```

The second command writes rows up to 8,196. The standalone design has 16,384 **scratchpad rows**, this instance 8,192. The command succeeds either way, so read `gateway.status`. A command the checker cannot resolve makes it forget the settings seen so far, and the status becomes `partial`. A clean status shows the packets stay in bounds, not that live buffers stay disjoint.

## Commands the instance lacks

An instance can also lack commands the design has. The bundled Radiance system removes three, each with its reason, in its [`sys.py`](../../examples/designs/radiance/spec/sys.py):

```python
    port = port.without(
        VPU_EXEC="The vector port requires a local dual-ported scratchpad.",
        SPAD_REQUANT="The base configuration omits the scratchpad requantization sequencer.",
        COUNTER_OP="The cluster instantiates zero performance counters.",
    )
```

A packet that uses one of them appears under `gateway.unavailable` with its index, command and reason. The status is then `unavailable`, or `out_of_range` when a row is also out of bounds. A program that needs such a command needs another legal implementation of that step, or hardware that supports it.

## Row guards on isolated RTL

The [receiver test](../../tests/integration/contracts/test_native_mailbox.py) elaborates the address and overlap expressions of the pinned receiver and checks two things on a smaller instance: where a row address wraps, and whether the overlap guard still recognizes the rows. A [placement check](../../tests/integration/contracts/test_gateway_allocations.py) then asks whether remapped buffers alias live rows, assuming each fenced batch completes before the next.

```sh
export MERLIN_TEST_ISSUER_SRC="$repos/mx-gemmini-mlir"
export MERLIN_TEST_MAILBOX_MATRIX="$repos/gemmini-mx"
export MERLIN_TEST_MAILBOX_SIMT="$repos/radiance"
python -m pytest -q -rs tests/integration/contracts/test_native_mailbox.py
```

The repositories must contain the commits pinned in the design's `provenance/sources.json`. Set `JAVA`, `SCALA_COMPILER`, `CHIPYARD_CLASSPATH`, `CHISEL_PLUGIN` and `MERLIN_FIRTOOL` as [`emit.sh`](../../tests/integration/contracts/conversion_reference/emit.sh) expects. These tests exercise isolated logic with supplied events. They are not execution on a complete integrated system.

For a shared receiver bank, [check posted writes against destination visibility](check-when-written-data-becomes-readable.md) before reusing rows.

For a **transfer between warps**, [check arrival, publication and acquisition](check-memory-shared-between-hardware-threads.md)
before treating a completed barrier as evidence of visibility.

## Replay a linked entry point

To see which instructions a linked worker reaches, replay it on the CPU from explicit state:

```sh
merlin design system examples/designs/radiance/spec --warp-elf "$ELF" --warp-call "$CALL"
```

`$CALL` is JSON with the register, memory and entry state. The `warp_call` section of the report records the accepted instruction counts and the reason for any refusal. The replay cannot show that a runtime made this call. The [issuer tests](../../tests/integration/contracts/test_system_issuer.py) run both checks.



See [scale transfers and bank ownership](check-loads-into-memory-in-use.md) for the independent loader checks.

See [controller row projection](check-memory-ranges-of-a-sequencer.md) for a resident product and its input/output overlap.

Next: [Check handoffs across control flow](check-handoffs-across-control-flow.md)
