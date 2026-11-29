"""Activation layout: where tensor permutations are paid for. A performance choice.

Every rewrite here is exact (it moves or cancels ``linalg.transpose`` through scalar
operations and never reorders arithmetic), but whether it pays depends on the
target: which layout its contraction engine or host code wants, and what a
remaining boundary transpose costs. So these passes are offered to an agent or a
backend, never applied by default.

* ``propagation.rewrite_module(module, pointwise_only=..., reduction_channel_block=...)``
  carries each demanded permutation through pointwise ops, static slices and
  ordered reductions, cancelling transposes that meet.
* ``islands.plan_islands(module, connected=...)`` and
  ``islands.rewrite_module(module, islands=..., maximum_added_operations=...)`` choose a
  permutation per same-rank region and realize it.

Both take normalized programs (``merlin.compiler.normalize``). ``docs/library.md``
records what they change on the release bundles; each result there was compared
bit for bit with the normalized program by the independent interpreter.
"""
