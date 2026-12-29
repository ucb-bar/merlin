import subprocess

import pytest

from merlin.oot.engines.base import ToolsMissing
from merlin.runtime.toolchain import Tools


@pytest.fixture
def tools():
    try:
        return Tools.find()
    except ToolsMissing as error:
        pytest.skip(str(error))


def test_a_device_object_can_call_the_math_library(tmp_path, tools):
    if not (tools.bin / "spike").is_file():
        pytest.skip("Spike is required to run the program")
    source, elf = tmp_path / "main.c", tmp_path / "main.elf"
    source.write_text("""#include <math.h>
#include <stdio.h>
volatile float x = 2.0f;
int main(void) {
    printf("%d %d %d\\n", (int)(1000 * expf(x)), (int)(1000 * logf(x)), (int)(1000 * powf(x, 0.5f)));
    return 0;
}
""")
    assert tools.link([source], elf) == ""
    run = subprocess.run([tools.bin / "spike", elf], check=True, capture_output=True, text=True)
    assert run.stdout.split() == ["7389", "693", "1414"]


def test_a_device_object_gets_no_heap(tmp_path, tools):
    source = tmp_path / "main.c"
    source.write_text("#include <stdlib.h>\nint main(void) { return malloc(8) == 0; }\n")
    assert "undefined reference to `malloc'" in tools.link([source], tmp_path / "main.elf")
