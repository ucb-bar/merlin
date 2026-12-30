import pytest

from merlin.oot.engines.base import ToolsMissing
from merlin.runtime.toolchain import Tools


@pytest.fixture
def tools():
    try:
        return Tools.find()
    except ToolsMissing as error:
        pytest.skip(str(error))


@pytest.fixture
def spike(tools):
    path = tools.bin / "spike"
    if not path.is_file():
        pytest.skip("Spike is required to run the program")
    return path
