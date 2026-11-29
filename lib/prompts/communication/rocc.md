---
id: communication/rocc
title: Custom-instruction command interface
requires: ["rocc"]
any: []
facts: ["Design.software.programming.ingress", "Design.software.programming.issue_order", "Design.software.programming.hazard_policy", "Design.software.programming.retirement", "Design.software.programming.completion", "Machine.units[].queue", "Machine.units[].in_flight", "Machine.latencies[].issue", "Machine.syncs[]"]
sources: ["merlin-full-model@e7df771e8: src/merlin/targetgen/generate_prompt.py", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/joint_pass_guidance.py"]
---

# Custom-instruction (RoCC-style) command interface

Applies when the host core drives the accelerator by executing custom instructions whose register
operands carry the command payload (`Design.software.programming.ingress` names a custom-instruction
port). Every accelerator command costs host instructions, so host issue is part of the kernel's time.

## Model to keep in mind

- One command is one host instruction plus the instructions that materialize its two register
  payloads (address arithmetic, field packing, constants). Payload construction often costs more
  than the custom instruction itself.
- Commands enter a finite command queue. When it is full, the host core stalls at the custom
  instruction (backpressure). Queue depth and per-queue in-flight limits come from
  `Machine.units[].in_flight` and `Machine.units[].queue`; never assume a depth.
- Units sharing a `queue` issue in program order; units with different `executes_on` may run
  concurrently. Overlap between load, compute and store engines is the main performance lever
  behind such a port.
- Hardware may track dependencies between queued commands (a reservation station or scoreboard,
  `Design.software.programming.hazard_policy`). Read exactly which hazards it tracks: local-store
  read-after-write, write-after-read, accumulator ordering, configuration capture. Anything it does
  not track is software's job.
- The command port is not ordered with the host's own loads and stores. A host read of a result
  buffer is legal only after a completion sync from `Machine.syncs[]` whose `orders` is
  `completion` and whose scope covers the producing unit, plus whatever host-visibility step
  `Design.software.programming.completion` requires.

## What to measure first

- Host instructions per accelerator command (dynamic, with loop trip counts), split into payload
  construction, the custom instruction, and loop overhead.
- Configuration commands per compute command. A ratio near one inside a loop is a red flag.
- Fences (full drains) per output tile and their cost in stalled cycles.
- Whether the host stalls on a full queue (issue bound) or the accelerator idles waiting for commands
  (host bound). These need different fixes.

## Levers

- **Fewer, larger commands.** Use the widest transfer and largest compute shape a single command
  accepts (from `Design.software.mappings.*.tile` and transfer limits). Helps when host issue
  dominates. Verify: command count and host instructions fall, outputs unchanged, cycles fall.
- **Hoist configuration out of loops.** Configuration that is invariant across a counted loop moves
  to the loop preheader. Legal only if the design's configuration persistence rule says the state
  survives intervening commands and no command in the body clobbers it. Verify: configuration count
  per inner iteration drops to zero; exact outputs.
- **Deduplicate configuration.** Drop a configuration command whose fields equal the decoded
  persistent state at that point. Requires decoding the state, not trusting a comment or an assertion
  in generated code. Unknown clobbers keep the command.
- **Keep payload construction cheap.** Precompute loop-invariant field packs; strength-reduce address
  arithmetic to pointer increments; keep the command loop counted rather than unrolled, so code size
  does not grow with problem size.
- **Rely on hardware dependency tracking where it is declared.** If the hazard policy tracks a local
  read-after-write, a fence between a load and the compute reading its rows is redundant. Remove only
  fences whose every hazard maps to a declared ordering fact; keep the rest.
- **Batch completion.** Wait for completion once per output block or epoch, not after every command.

## Correctness hazards

- Encoding fields by hand. Derive opcode, function fields and payload bit positions from the
  design's ISA facts; a correctly named instruction with one field in the wrong position decodes
  cleanly and computes something else.
- Reading results from host memory without a completion sync and the declared visibility step.
- Treating a sync whose `orders` is `issue` (accepted, not finished) as completion.
- Hoisting configuration past a command that implicitly resets or reinterprets it.
- Assuming the queue drains between kernels; leftover in-flight work from a previous call races the
  next call's setup.

## Anti-patterns

- A fence after every command "to be safe" and then attributing the slowdown to the array.
- Unrolling the whole command stream so static code grows with tensor size.
- Hardcoding queue depth, tile size, or opcode values in the emitter.
- Counting commands as a performance score; only complete-call cycles on the target decide.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
