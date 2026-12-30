# Semantics of command kernels

Every theorem about configuration writes is stated against this model, defined in [semantics.lean](../../compiler/schedule/commands/semantics.lean). Python has no executable counterpart, so read this page before you change a statement.

A kernel runs its dynamic instances in program order against a device. The configuration of the device is a total map from field names to integers (`Config`). The device also has a hidden state of any type `H`. The projection of the adapter decides the configuration effect of each call. A `World` supplies everything else and is universally quantified in every theorem:

- An ordered call clobbers its `clobbers`, to values the world picks, then applies its `writes` in order. Unless it is a pure write, it also emits an event and acts on the hidden state.
- A pure write changes only the configuration and emits no event.
- A call with no effects (`None`) or unordered effects emits an event. Then the world may set the configuration and the hidden state to anything.

The observable behaviour (`Kernel.observe`) is the ordered list of events together with the final configuration and hidden state. An event is the call, its loop environment and the whole configuration in force when it issued.

## What the model takes for granted

- The declared effects of the adapter are true of the hardware: purity, ordering, reads, writes and clobbers.
- A call with unknown or unordered effects acts at its program point. If the configuration writes of an unordered call could land after later calls, the model does not cover it.
- `Adapter.WellFormed` is what `ConfigurationEffects.__post_init__` enforces. The proofs need it: a pure write that clobbered would not be removable.

Back: [Lean proofs](README.md)
