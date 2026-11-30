"""Steps: the units a loop is built from.

A step is an object with a ``name`` and ``run(ctx) -> StopReason | RETRY | None``.
It reads and writes the :class:`~merlin.agent.nodes.steps.base.RoundContext` of
the current round: ``None`` continues to the next step, ``RETRY`` reruns the
round from its first step (after a rate limit), and a ``StopReason`` ends the run.

==========  =================================================================
step        does
==========  =================================================================
Brief       rebuilds the feedback brief from the recorded rounds
Turn        runs one subagent turn and handles rate limits and dead turns
Snapshot    copies the workspace so the grade sees exactly what the turn left
Grade       runs the grading ladder outside the sandbox
Audit       flags commands, file changes and tool calls naming hidden paths
Review      asks a read-only subagent for problems the grade may not show
Record      appends the round to the run state and checkpoints it
Version     commits the graded snapshot (compiler runs)
Decide      applies the stop rules
==========  =================================================================

Steps after ``Record`` need the round's verdict and run when the round is decided:
at once, or in round order with background grading (:mod:`.background`).
"""
