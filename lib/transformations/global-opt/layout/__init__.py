"""Activation layout: where tensor permutations are paid for.

Every rewrite here is exact (it moves or cancels ``linalg.transpose`` through scalar
operations and never reorders arithmetic). A rewrite is kept only where a permutation
disappears: it cancels against another one, merges with it, becomes a view, or ends on
a stored weight and is applied once at load. A transpose that would only move stays
where it was, because what a moved transpose costs depends on the target. So the pass
adds no permutation, no byte moved by one and no operation's work on any target. It
is the transform a plan runs when it names none.

``propagation.rewrite_module(module, pointwise_only=..., reduction_channel_block=...)``
carries each transpose through pointwise ops, static slices and ordered reductions
toward a transpose it can cancel.

It takes normalized programs (``merlin.compiler.normalize``). ``docs/library.md``
records what it changes on the release bundles; each result there was compared
bit for bit with the normalized program by the independent interpreter.
"""
