Make the supplied Gemmini compiler generate faster code for dense matrix products. It is already functionally correct.

Start from the placed MLIR, the assigned public cases and the baseline grade. Find what the slow programs spend their cycles on, then write or adopt compiler passes that reduce it. Derive every tile size, transfer length and storage choice from the shape and the design's limits, so the rule also holds for shapes you have not seen. Keep a correct fallback for inputs a rule does not cover.

Keep the numerical results and the device work of every product. Check outputs before you measure cycles, and measure one change at a time.

In your report, list each change: what it does, where it came from if you did not write it, when it applies, and the cycles before and after.
