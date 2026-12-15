# Atlas native image compiler pilot

Implement the xDSL conversions from the placed `merlin.placed` calls to private arithmetic functions to
Atlas's tile and ISA dialects and emit a native `program.bin`. Use the published
spec, encodings and numerics in $DESIGN. Derive code from the program's shapes,
tile dependencies and numerical contract. Use one lowering for all captures.

Emit the typed buffer ABI and a compile receipt with the IR after every stage.
Preserve the ordered BF16 result and every output. Include a test for each
optimization, especially when a partial can remain on the device.

Penguin grades the image against CPU PyTorch bytes before reporting device
cycles. The performance stage compares the same input with a private
handwritten compiler. The final grade checks different captures and reports
strict schedule admission.
