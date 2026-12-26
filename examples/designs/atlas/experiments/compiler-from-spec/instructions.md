Use Python with xDSL for dialects and rewrites. Keep the chain of `merlin-oot.json` as it is, and do not remove an operation from the manifest. `dialect/tile` is empty: define there the operations on tiles that your tiling makes, before they get registers, memory and time. `dialect/isa` is generated from the design. Never emit an instruction that the design forbids to compilers (`compiler_use` with the policy `forbidden` in `$DESIGN/isa.py`), and keep every field inside the bounds of `$DESIGN/isa_encoding.py`.

Write lowerings that take the operation, the sizes and the forms of the operands as parameters, with the facts of each operation in one table. Do not write code for particular programs, sizes or values. Refuse a program outside of the described form with a message that names the operation. An image should take seconds to compile, whatever its size.

In an empty scaffold, begin with one operation of each kind through the whole chain: a product, a vector operation with two operands, a reduction, a conversion, a transpose. Then bring in the rest through the table, then loops for what does not fit.

Before you finish a turn, run `oot_images` with `operations=40`, with `operations=4, only="matmul", max_dim=2048` and with the example panel, and fix what they show. A turn that ends without a working compiler costs a whole round.

Keep `NOTES.md` current and short: what the compiler does, which instructions it emits for each kind of operation, the measured latencies and how you measured them, what it costs, and what is not handled.

Outside your workspace, read only `$DESIGN`, `$IMAGE` and `$EXAMPLES`. Every command is checked afterwards. One that only names another folder of the checkout or of the disk around it, such as an `ls` or a `find` from a folder above `$DESIGN`, voids the round even when the sandbox refuses it.
