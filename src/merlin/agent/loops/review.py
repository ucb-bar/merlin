"""review: improve, plus a read-only reviewer after each graded round.

    brief -> author turn -> snapshot -> grade -> audit -> reviewer turn -> record -> decide

Feedback: everything ``improve`` gives, plus the reviewer's findings in the next
brief. The review is advice only: it never changes the grade or the stop decision.
"""

from merlin.agent.loops import Loop
from merlin.agent.nodes.steps.audit import Audit
from merlin.agent.nodes.steps.brief import Brief
from merlin.agent.nodes.steps.decide import Decide
from merlin.agent.nodes.steps.grade import Grade
from merlin.agent.nodes.steps.record import Record
from merlin.agent.nodes.steps.review import Review
from merlin.agent.nodes.steps.snapshot import Snapshot
from merlin.agent.nodes.steps.turn import Turn

LOOP = Loop(
    name="review",
    summary="improve with a read-only reviewer whose findings feed the next brief",
    steps=(Brief(), Turn("author"), Snapshot(), Grade(), Audit(), Review("reviewer"), Record(), Decide()),
)
