"""improve: one author edits the workspace; an independent grader scores it; the grade comes back as the brief.

    brief -> author turn -> snapshot -> grade -> audit -> record -> decide

Feedback: the grading ladder's checks, regressions against earlier rounds, and
the author's own last report. Stops when solved, or on a budget, plateau,
surrender after ``min_rounds``, a flagged audit, or an outside interruption.
"""

from merlin.agent.loops import Loop
from merlin.agent.nodes.steps.audit import Audit
from merlin.agent.nodes.steps.brief import Brief
from merlin.agent.nodes.steps.decide import Decide
from merlin.agent.nodes.steps.grade import Grade
from merlin.agent.nodes.steps.record import Record
from merlin.agent.nodes.steps.snapshot import Snapshot
from merlin.agent.nodes.steps.turn import Turn

LOOP = Loop(
    name="improve",
    summary="author turn, independent grade, feedback brief; repeat until solved or a budget runs out",
    steps=(Brief(), Turn("author"), Snapshot(), Grade(), Audit(), Record(), Decide()),
)
