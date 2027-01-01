# Radiance

Two [Muon](../muon/README.md) cores and a matrix unit they command through **memory-mapped registers**. The directory holds only [`spec/sys.py`](spec/sys.py), a profile of the single-cluster simulator.

| Part | Declared |
|---|---|
| Cores | The Muon core, twice |
| Matrix unit | One shared role with the commands of the MX-Gemmini design, on a 16 by 16 mesh |
| Receiver | Revision `266c593` accepts 30 command headers. Transfers have a 6-bit column count. Loads have a 13-bit block stride and bypass scaling. Encode the unused scale as zero |
| Commands withheld | Vector, requantization and counter operations, four later loop settings and the queue query |
| Shared memory | 128 KiB in four banks. Each bank queues two writes |
| Private accumulator | One 32 KiB bank, 256 rows of 128 bytes |
| Command mailbox | Four payload registers, a submit register and a busy register, 32 bits each |
| Handoffs | Matrix unit to threads and back, as ordered steps |

The matrix commands come from a sibling design: `systems` takes `mx_gemmini: Design` and binds its commands without copying an opcode.

```sh
merlin design system examples/designs/radiance/spec --qualify
```

`Mailbox.completed` decodes a recorded trace of register accesses and accepts a command only after a poll saw the unit idle. A compiled object shows that polling instructions are present. It cannot show what a poll returned.

The generated cluster maps the mailbox at `0x40084000`. In an isolated RTL run the last row reached SRAM two cycles after the receiver went idle, even with no injected stalls. A software handoff still needs a trace of the poll and the reads. The full cluster and its numerical modes remain unqualified.

| To check | Page |
|---|---|
| Commands against the storage of this instance | [Check commands against a system](../../../docs/03-check-a-design-against-hardware/check-commands-against-a-system.md) |
| The two handoffs in a scheduled program | [Check handoffs across control flow](../../../docs/03-check-a-design-against-hardware/check-handoffs-across-control-flow.md) |
| When a queued write becomes readable | [Check when written data becomes readable](../../../docs/03-check-a-design-against-hardware/check-when-written-data-becomes-readable.md) |

The [radiance](https://github.com/ucb-bar/radiance), [radiance-mlir](https://github.com/ucb-bar/radiance-mlir) and [mx-gemmini-mlir](https://github.com/ucb-bar/mx-gemmini-mlir) sources are pinned in [`provenance/sources.json`](provenance/sources.json).
