# Radiance

Two [Muon](../muon/README.md) cores and a matrix unit they command through **memory-mapped registers**. The directory holds only [`spec/sys.py`](spec/sys.py), a profile of the single-cluster simulator.

| Part | Declared |
|---|---|
| Cores | The Muon core, twice |
| Matrix unit | One shared role with the commands of the MX-Gemmini design, on a 16 by 16 mesh |
| Commands withheld | `VPU_EXEC`, `SPAD_REQUANT` and `COUNTER_OP`, which this build does not provide |
| Shared memory | 128 KiB in four banks. Each bank queues two writes |
| Command mailbox | Four payload registers, a submit register and a busy register, 32 bits each |
| Handoffs | Matrix unit to threads and back, as ordered steps |

The matrix commands come from a sibling design: `systems` takes `mx_gemmini: Design` and binds its commands without copying an opcode.

```sh
merlin design system examples/designs/radiance/spec --qualify
```

`Mailbox.completed` decodes a recorded trace of register accesses and accepts a command only after a poll saw the unit idle. A compiled object shows that polling instructions are present. It cannot show what a poll returned.

Status: no hardware run confirms the profile. The mailbox addresses at run time, the idle observations and every numerical mode of the matrix unit are open.

| To check | Page |
|---|---|
| Commands against the storage of this instance | [Check commands against a system](../../../docs/03-check-a-design-against-hardware/check-commands-against-a-system.md) |
| The two handoffs in a scheduled program | [Check handoffs across control flow](../../../docs/03-check-a-design-against-hardware/check-handoffs-across-control-flow.md) |
| When a queued write becomes readable | [Check when written data becomes readable](../../../docs/03-check-a-design-against-hardware/check-when-written-data-becomes-readable.md) |

The [radiance](https://github.com/ucb-bar/radiance), [radiance-mlir](https://github.com/ucb-bar/radiance-mlir) and [mx-gemmini-mlir](https://github.com/ucb-bar/mx-gemmini-mlir) sources are pinned in [`provenance/sources.json`](provenance/sources.json).
