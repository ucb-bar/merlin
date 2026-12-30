# Compare a design with elaborated RTL

After this page you can see which declarations of your design the **RTL** confirms.

Merlin reads elaborated RTL through CIRCT and collects facts: memories with their geometry, selector comparisons in the decoder, command ports. It then joins them to the names you gave in `config.py` and `isa_encoding.py`.

```sh
SPEC=examples/designs/gemmini/spec
HW=/path/to/elaborated/hw-ir          # generic CIRCT HW IR with source locations
merlin circt extract --design "$SPEC" --hw "$HW" --out "$OUT/facts"
merlin circt coverage "$OUT/facts" --design "$SPEC" --commands "$SPEC" --out "$OUT/coverage.json"
```

Use `--fir "$FIR"` when you have elaborated FIRRTL instead. The facts describe one elaboration, so extract again when the build changes.

The coverage report sorts every item into three groups: a declared fact the RTL confirms, a declared fact with no evidence, and an RTL observation nothing in the design is bound to. The second group is your work list. `schedule_literals` counts the declared values the same way, as `checked_with_rtl` or `spec_only`. [Notebook 02a](../../examples/tutorials/02a-rtl-and-numerical-validation.ipynb) reads a report step by step.

## Without the sources

A decoder keeps its mask and value even when the source tree is gone. Merlin still binds such a comparison to an instruction when exactly one encoding matches. If you have the sources, pass `--source-root` so that source lines resolve.

Next: [Test each instruction on a simulator](test-each-instruction-on-a-simulator.md)
