"""``python -m merlin.agent``: see :mod:`merlin.agent.cli`."""

import sys

from merlin.agent.cli import main

if __name__ == "__main__":  # a study's spawned run processes import this module too
    sys.exit(main())
