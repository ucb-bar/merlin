# Reordering and product rules

Two proved rules are not about one pass. They judge a schedule, whoever made it, so a new or edited pass needs no new proof.

## Reordering

[reorder.lean](../reorder.lean) describes a command by the memory it reads and writes. The rule accepts a new order of the same commands when each command that moved passes only commands it shares no written memory with.

| Theorem | Says |
|---|---|
| `reordered_sound` | Whatever the commands compute, the new order leaves the same memory |
| `any_order` | The same for every interleaving of two independent streams, which is what hardware does when it runs them at the same time |
| `rewritten_sound` | A command may also go when an earlier one like it is still in effect |

`verify_stream_fusion` uses the rule. Every change a pass asks for with `steps` is judged by it, and so can any other pass over a schedule, through `verification/rewrite.py`. That module is trusted to say what each command touches.

## Products

[products.lean](../products.lean) reads a schedule as a list of epochs. Everything in one epoch may overlap, and the epochs wait for each other. The rule walks through the schedule once and remembers what each memory row holds.

| Theorem | Says |
|---|---|
| `accepted_computes_product` | An accepted schedule writes exactly `A * B`, for every value of `A` and `B`, every starting memory and every order the hardware picks inside an epoch |
| `int8_product` | The same for int8 inputs and wrapping int32 sums |

`verify_dense_panel_pipeline` applies the rule to every schedule it can expand to at most 4096 commands.

## Not proved

- The expansion of a loop nest into flat commands, and how the adapter reads each call (`dense/replay.py`).
- The symbolic z3 checks, which cover schedules of any length.
- Bias, gathered loads and weights kept from an earlier call. The rule has no description of them and is not applied to them.

Convolutions, products with a bias, saturating sums and maximum pools follow the same idea in `verification/windows.py`. Each memory row remembers which input rows and which steps of K it adds up, and a store must write exactly what its output elements need. That rule is tested on changed schedules, not proved.

Back: [Lean proofs](README.md)
