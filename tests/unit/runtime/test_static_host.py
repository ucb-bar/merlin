import shutil
import subprocess

import pytest

from merlin.runtime.abi import Param, signature
from merlin.runtime.graph import link_regions
from merlin.runtime.static import static_driver


@pytest.mark.parametrize("native", [
    [],
    [Param("arg", "i32", (1,), output=True), Param("out", "i32", (1,), output=True)],
    [Param("arg", "f32", (1,)), Param("out", "i32", (1,), output=True)],
    [Param("arg", "i32", (2,)), Param("out", "i32", (1,), output=True)],
])
def test_static_driver_checks_native_signature(native):
    graph = link_regions([dict(target="host", inputs=["x"], outputs=["y"])], ["y"], lambda _: None, inputs=["x"])
    types = {"x": Param("x", "i32", (1,)), "y": Param("y", "i32", (1,))}
    with pytest.raises(ValueError, match="phase.*signature"):
        static_driver(graph, inputs=["x"], returns=["y"], types=types, entries=[("phase", native)])


@pytest.mark.parametrize(("size", "name"), [(0, "arg"), (1, "out")])
def test_static_driver_compiles_native_prototypes_and_empty_slots(tmp_path, size, name):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    tensor = f"tensor<{size}xi32>"
    native = signature(f"""
    func.func @forward(%{name}: {tensor}) -> {tensor} {{
      func.return %{name} : {tensor}
    }}""")
    graph = link_regions([dict(target="host", inputs=["x"], outputs=["y"])], ["y"], lambda _: None, inputs=["x"])
    types = dict(zip(("x", "y"), native, strict=True))
    driver = static_driver(graph, inputs=["x"], returns=["y"], types=types, entries=[("phase", native)])
    assert bool(driver.workspace_bytes) == bool(size)
    source = tmp_path / "driver.c"
    source.write_text(driver.source)
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-fsyntax-only", source], check=True)
