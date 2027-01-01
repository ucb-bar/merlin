# Check a design against hardware

After this page you know how much each kind of check proves about a design, and you can generate one **exact test**.

A design that loads agrees with itself. That says nothing about the chip. Each further step proves less than it seems to:

| Evidence | What it establishes |
|---|---|
| An instruction count | The vocabulary |
| A decoded example | One predicate of one encoding |
| A CPU replay | An equation, on the inputs you chose |
| A comparison with RTL or an independent model | The observations named in that test |

None of them alone shows that a compiler may use an instruction, that a model is covered or that anything is fast.

## One exact test

Start with a test that needs no hardware. For the bundled Gemmini design this multiplies `[16,48] × [48,16]` over three 16-term panels:

```sh
$ merlin design generate examples/designs/gemmini/spec --case three_panels --out "$OUT/three-panels"
$ jq -c '.checks, .minimum_tile_storage' "$OUT/three-panels/test.json"
{"numerical":"exact_integer","reference_matches_mathematical_product":true,"device_execution":"not_checked"}
{"bytes":{"scratchpad":512,"accumulator":1024},"fits":true}
```

`test.json` also holds the inputs and exact outputs. Read `device_execution`: the arithmetic and the minimum storage were checked, and no device ran.

## Pages in reading order

1. [Compare a design with elaborated RTL](compare-a-design-with-elaborated-rtl.md)
2. [Test each instruction on a simulator](test-each-instruction-on-a-simulator.md)
3. [Inventory the bundled designs](inventory-the-bundled-designs.md)
4. [Independent checks of the bundled designs](independent-checks-of-the-bundled-designs.md)
5. [External references of the bundled designs](external-references-of-the-bundled-designs.md)
6. [Check consecutive starts of a sequencer](check-consecutive-starts-of-a-sequencer.md)
7. [Check the timing of memory loads](check-the-timing-of-memory-loads.md)
8. [Check a design with whole models](check-a-design-with-whole-models.md)
9. [Check binaries against their placed programs](check-binaries-against-their-placed-programs.md)
10. [Check rounding when sums are split](check-rounding-when-sums-are-split.md)
11. [Check commands against a system](check-commands-against-a-system.md)
12. [Check handoffs across control flow](check-handoffs-across-control-flow.md)
13. [Check when written data becomes readable](check-when-written-data-becomes-readable.md)
14. [Check memory shared between hardware threads](check-memory-shared-between-hardware-threads.md)
15. [Check loads into memory in use](check-loads-into-memory-in-use.md)
16. [Check memory ranges of a sequencer](check-memory-ranges-of-a-sequencer.md)
17. [Replay resident products](replay-resident-products.md)
18. [Check row issue order](check-row-issue-order.md)
19. [Check operands held in vector registers](check-operands-held-in-vector-registers.md)

Next: [Compare a design with elaborated RTL](compare-a-design-with-elaborated-rtl.md)
