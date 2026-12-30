# Check the waits of a schedule

A device works while the host goes on issuing commands, so a schedule must say where the host waits. After this page you can tell which waits a schedule needs and read the checker's objections.

## What a wait orders

Devices offer several **synchronization** instructions, and they are not interchangeable. The machine model of a design declares for each one what it orders ([machine.py](../../src/merlin/compiler/schedule/machine.py)):

```python
SYNC_ORDERS: tuple[str, ...] = ("completion", "issue", "visibility", "arrival")
```

`completion` means the named work has finished. `issue` means the device accepted the command and nothing more. `visibility` means writes in one memory are visible to its readers, without saying that a unit has finished. `arrival` orders the parties of a barrier against each other.

Only `completion` may stand between a producer and a consumer of its result. The word fence hides the difference: an instruction can read like a fence and order only issue. A consumer that relies on such a wait reads data that does not exist yet, at full speed and without an error.

## Scope and partial drains

A wait also declares what it covers: one unit, one memory, or everything. `require_completion` in the same file decides whether a wait covers a given launch. The wait must order completion and drain fully, on the same scope as the producer, such as the same channel, and the design must qualify the launch for these operands.

A partial drain waits until a given number of **transfer**s remain outstanding. It completes no particular transfer, so a consumer of one that remains still needs its own wait.

## What the checker says

In the output of `merlin schedule commands --effects`, `awaits` lists the events each command waits for ([example](optimize-the-commands-of-one-dispatch.md)). Replaying the commands reports, among others ([verify.py](../../src/merlin/compiler/schedule/commands/verify.py)):

```python
return f"{call.instr}: orders {wait.orders!r}, not completion"
return f"{call.instr}: no qualified completion scope"
f"{producer.instr}: produces token {token!r} that nothing awaits. ..."
```

The second message appears when the **RTL** facts leave the scope of a completion unknown, and the proof stops there.

The checker reports a missing or wrong wait and never a redundant one, because advice to remove a wait is the one edit that can make a schedule wrong. A passing check establishes order on the device. That the host sees the final stores is a separate obligation.

Next: [Turn measurements into a compiler rule](turn-measurements-into-a-compiler-rule.md)
