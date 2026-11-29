Merlin tools `circt_extract` and `circt_show` give hardware facts read from the RTL, each tied to the source line it comes from.

- `circt_show(facts)` lists every fact in an extracted directory; `circt_show(facts, fact)` shows one fact with its IR operations and source excerpts, and `kind` filters the list (for example `command`, `memory`, `array`). Facts include the accepted command encodings, operand fields, memory sizes and the compute array's shape.
- `circt_extract(fir | hw, top, source_root, out)` lowers RTL with CIRCT and extracts the facts. It needs CIRCT's `firtool`, which may not be installed; prefer an existing facts directory when the task provides one.
