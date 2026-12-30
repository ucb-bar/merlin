Merlin tool `circt_show` gives hardware facts read from this design's RTL, each tied to the source line it comes from. The run has already extracted them.

- `circt_show()` lists every fact; `circt_show(fact)` shows one fact with its IR operations and source excerpts, and `kind` filters the list (for example `command`, `memory`, `array`). Facts include the accepted command encodings, operand fields, memory sizes and the compute array's shape.
