Use Python with xDSL for dialects and rewrites. Keep the chain of `merlin-oot.json` as it is, and do not remove an operation from the manifest. `dialect/layer` is empty: define there the hardware layers that your compiler makes from the operations, before they get registers and waits. `dialect/isa` is generated from the design. Never emit an instruction that the design forbids to compilers (`compiler_use` with the policy `forbidden` in `$DESIGN/isa.py`), and keep every field inside its bounds.

The compiler runs without Merlin, so it cannot import `merlin` or load the design. Copy the facts that it needs from `$DESIGN` into tables of your own.

Write lowerings that take the operation, the sizes and the forms of the operands as parameters, with the facts of each operation in one table. Do not write code for particular programs, sizes or values. Refuse a program outside of the described form with a message that names the operation. An image should take seconds to compile, whatever its size.

In an empty scaffold, begin with one operation of each kind through the whole chain: an elementwise operation, a product, a convolution, a pooling. Wait for each layer before you configure the next one. Then bring in the rest through the table, then the cut into several layers.

Before you finish a turn, run `oot_images` with `operations=40`, with `operations=8, only="matmul,matmul_bias_relu,matmul_per_channel,convolution,convolution_bias_relu,convolution_per_channel_relu", max_dim=1024` and with the example panel, and fix what they show, the notes of right programs too. A turn that ends without a working compiler costs a whole round.

Keep `NOTES.md` current and short: what the compiler does, which layers it makes for each kind of operation, how it cuts them, and what is not handled.

Outside your workspace, read only `$DESIGN`, `$IMAGE` and `$EXAMPLES`. Every command is checked afterwards. One that only names another folder of the checkout or of the disk around it, such as an `ls` or a `find` from a folder above `$DESIGN`, voids the round even when the sandbox refuses it.
