import shutil
import subprocess

import pytest

from merlin.runtime.abi import Param, signature
from merlin.runtime.graph import link_regions
from merlin.runtime.static import HOST_TEMPORARY_ALIGNMENT, static_driver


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


def test_static_driver_executes_native_and_callback_regions(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    regions = [
        dict(target="host", inputs=["input"], outputs=["a"]),
        dict(target="device", inputs=["a"], outputs=["b"]),
        dict(target="host", inputs=["b"], outputs=["result"]),
    ]
    graph = link_regions(regions, ["result"], lambda _: None, inputs=["input"])
    types = {slot: Param(slot, "i32", (4,)) for slot in ("input", "a", "b", "result")}
    native = [Param("source", "i32", (4,)), Param("out", "i32", (4,), output=True)]
    driver = static_driver(graph, inputs=["input"], returns=["result"], types=types,
                           entries=[("add_two", native), ("device_call", None), ("add_two", native)])
    # Only two 16-byte values are live at once. The last host result can reuse the first one's storage.
    assert driver.workspace_bytes == 32
    source = tmp_path / "mixed.c"
    source.write_text(driver.source + """
void add_two(const int32_t *input, int32_t *out) {
    for (int i = 0; i < 4; ++i) out[i] = input[i] + 2;
}

int device_call(void *context, const void *const *inputs, void *const *outputs) {
    int factor = *(const int *)context;
    if (factor < 0) return 7;
    const int32_t *input = inputs[0];
    int32_t *out = outputs[0];
    for (int i = 0; i < 4; ++i) out[i] = input[i] * factor;
    return 0;
}

int main(void) {
    int32_t input[] = {-5, 0, 2, 11}, out[4] = {0};
    const void *inputs[] = {input};
    void *outputs[] = {out};
    _Alignas(16) unsigned char workspace[32];
    int factor = 3;
    if (merlin_forward(&factor, inputs, outputs, workspace, 31) != -1) return 1;
    factor = -1;
    if (merlin_forward(&factor, inputs, outputs, workspace, 32) != 7) return 2;
    for (int i = 0; i < 4; ++i) if (out[i] != 0) return 3;
    factor = 3;
    if (merlin_forward(&factor, inputs, outputs, workspace, 32) != 0) return 4;
    for (int i = 0; i < 4; ++i) if (out[i] != (input[i] + 2) * factor + 2) return 5;
    return 0;
}
""")
    binary = tmp_path / "mixed"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-O2", source, "-o", binary], check=True)
    subprocess.run([binary], check=True)


def test_static_driver_reuses_temporary_storage_between_host_regions(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    regions = [dict(target="host", inputs=[src], outputs=[dest]) for src, dest in (("x", "y"), ("y", "z"))]
    graph = link_regions(regions, ["z"], lambda _: None, inputs=["x"])
    types = {slot: Param(slot, "i32", (1,)) for slot in ("x", "y", "z")}
    native = [Param("input", "i32", (1,)), Param("output", "i32", (1,), output=True)]
    driver = static_driver(graph, inputs=["x"], returns=["z"], types=types,
                           entries=[("store", native), ("load", native)],
                           host_temporaries={"store": 32, "load": 64})
    assert driver.workspace_bytes == HOST_TEMPORARY_ALIGNMENT + 64
    source = tmp_path / "temporary.c"
    source.write_text(driver.source + """
static int8_t *first;
void store(const int32_t *input, int32_t *out, int8_t *temporary) {
    first = temporary;
    temporary[31] = 9;
    *out = *input + 1;
}
void load(const int32_t *input, int32_t *out, int8_t *temporary) {
    temporary[63] = 3;
    *out = first == temporary ? *input + temporary[63] : 0;
}
int main(void) {
    _Alignas(64) unsigned char workspace[128];
    int32_t x = 1, result = 0;
    const void *inputs[] = {&x};
    void *outputs[] = {&result};
    if (merlin_forward(NULL, inputs, outputs, workspace + 1, sizeof(workspace)) != -1) return 1;
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof(workspace))) return 2;
    return result != 5;
}
""")
    binary = tmp_path / "temporary"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-O2", source, "-o", binary], check=True)
    subprocess.run([binary], check=True)
