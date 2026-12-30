from pathlib import Path

import pytest

from merlin.tools.circt.dataflow import Flow, parse_sources
from merlin.tools.circt.ir import Design
from merlin.tools.circt.sources import Sources

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "circt"


@pytest.fixture(scope="session")
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def design() -> Design:
    return Design.load(FIXTURES / "accel.generic.mlir", "Top")


@pytest.fixture(scope="session")
def sources() -> Sources:
    return Sources(FIXTURES)


@pytest.fixture(scope="session")
def flow(design) -> Flow:
    return Flow(design, parse_sources(design, ["Top:io_cmd_*"]))
