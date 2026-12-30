# Whole program judge

`whole_program.py` runs the source and the compiled binary on named inputs. Both give every output as a graph of integer operations. The judge, [whole_program.lean](../whole_program.lean), decides whether two graphs are equal, and [whole_program_proof.lean](../whole_program_proof.lean) proves the judge right.

## How the judge decides

It turns each graph into a sum of products, and drops a wrap or a clip where the ranges allow it. A part that depends on one number is instead tried on every value of that number (`one_variable.py`) and gets a name. Parts with equal results get the same name.

## What is proved

`Program.proved_sound`: outputs that the judge accepts are equal for every input. The theorem assumes two things about the numbers that Lean cannot see:

- `Tried`: the named parts give the results that were found by trying every value.
- `World.comm`: float add, multiply, min, max and equality do not depend on the order of their operands.

It does not cover how Python reads the source language, RISC-V and the commands of the design into a graph. Those rules are tested against the reference interpreter, Spike and the RTL.

## What a verdict assumes about the caller

- Arguments do not overlap, start at multiples of 64 bytes and are not inside the data or the stack of the function.
- The stack pointer is a multiple of 16 with 1 MiB of room below it, and everything lies between 2^12 and 2^56.
- Floats round to the nearest number, and no command is still running.

Nothing else is assumed. Registers, memory and accelerator state that the function did not set itself are unknown, and an output that depends on them is not proved.

## What the function must do in return

The function may write only its outputs, its stack and its own static data. It hands back the registers that its caller still uses, and waits for its commands before it returns. What is below the stack pointer is lost, because an interrupt may use it. The map of the linker says which static data came from the object file of the compiler, so grading keeps both files beside the binary.

## Three more rules

- Commands see what the host stored before them, without a wait. The other direction needs one. This is how RoCC accelerators behave, and the check relies on it.
- Where MLIR leaves a result open, a proof asks for the result that RISC-V gives. This is the case when a float does not fit the integer it is converted to. Such an input is never used to call a program wrong.
- Only `forward` is judged. Another function in the same object file could still replace one of the caller's.

Back: [Lean proofs](README.md)
