"""The same optimizer with access to expert implementations through CCA."""

from merlin.agent.experiments import Level

LEVEL = Level(number=4, name="Expert analysis", parent=3, adds=("cca",))
