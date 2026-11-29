"""compiler: improve, for an out-of-tree compiler repository, with every graded round committed.

    brief -> author turn -> snapshot -> grade -> audit -> record -> version -> decide

The workspace is a ``merlin.oot.v1`` repository (scaffolded, copied from a
template, or seeded from an earlier run). Every graded snapshot is committed to
``<run_dir>/oot.git``; when the run stops, the architect writes ``experiment/REPORT.md``
and ``experiment/reproduce.json`` and tags the result ``version-<n>``.
"""

from merlin.agent.loops import Loop
from merlin.agent.nodes.steps.audit import Audit
from merlin.agent.nodes.steps.brief import Brief
from merlin.agent.nodes.steps.decide import Decide
from merlin.agent.nodes.steps.grade import Grade
from merlin.agent.nodes.steps.record import Record
from merlin.agent.nodes.steps.snapshot import Snapshot
from merlin.agent.nodes.steps.turn import Turn
from merlin.agent.nodes.steps.version import Version

LOOP = Loop(
    name="compiler",
    summary="improve an out-of-tree compiler repository; every graded round is committed and the result versioned",
    steps=(Brief(), Turn("author"), Snapshot(), Grade(), Audit(), Record(), Version(), Decide()),
)
