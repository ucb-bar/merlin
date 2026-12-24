# Independent stress test

Checks a compiled backend with random programs, outside the Merlin and h193 graders.
Never put this folder, its seeds or its results in front of a compiler author under test.

    gen.py SEED COUNT OUT.jsonl WORKERS [OPS]   random programs of the 57 operations, with exact answers
    run.py PKG IN.jsonl OUT.json WORKERS        compile, run on Spike, compare every byte
    huge.py FOUND.jsonl OUT.jsonl               quantized float division by divisors of every magnitude

run.py also fails a program that writes outside its outputs or changes an input, and counts CPU float instructions
inside the kernel. Shared with the real flow: the PyTorch capture tool, the LLVM and GCC tools, Spike and boot code.

The scripts name the tools of the machine they ran on; change those paths to run them elsewhere. `gen.py` makes the same
programs again from the same seed.
