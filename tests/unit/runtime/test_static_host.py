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


_MASK = """
#map = affine_map<(d0) -> (d0)>
module {
  func.func @forward(%x: tensor<5xf32>) -> tensor<5xi1> {
    %empty = tensor.empty() : tensor<5xi1>
    %mask = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
        ins(%x : tensor<5xf32>) outs(%empty : tensor<5xi1>) {
    ^bb0(%v: f32, %o: i1):
      %zero = arith.constant 0.0 : f32
      %r = arith.cmpf ogt, %v, %zero : f32
      linalg.yield %r : i1
    } -> tensor<5xi1>
    return %mask : tensor<5xi1>
  }
}
"""
_SELECT = """
#map = affine_map<(d0) -> (d0)>
module {
  func.func @forward(%mask: tensor<5xi1>, %x: tensor<5xf32>) -> tensor<5xf32> {
    %empty = tensor.empty() : tensor<5xf32>
    %y = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}
        ins(%mask, %x : tensor<5xi1>, tensor<5xf32>) outs(%empty : tensor<5xf32>) {
    ^bb0(%m: i1, %v: f32, %o: f32):
      %minus = arith.constant -1.0 : f32
      %r = arith.select %m, %v, %minus : f32
      linalg.yield %r : f32
    } -> tensor<5xf32>
    return %y : tensor<5xf32>
  }
}
"""


def test_i1_parameters_are_one_byte_per_element():
    mask = Param("mask", "i1", (1, 32, 32))
    assert (mask.ctype, mask.nbytes, mask.declaration()) == ("uint8_t", 1024, "const uint8_t *mask")
    assert [(p.element, p.ctype, p.nbytes, p.output) for p in signature(_SELECT)] == [
        ("i1", "uint8_t", 5, False), ("f32", "float", 20, False), ("f32", "float", 20, True)]


def test_i1_slot_crosses_lowered_host_regions_as_bytes(tmp_path):
    """A boolean produced by one lowered host region and read by the next one (SmolVLA's patch mask)."""
    from merlin.infra.toolchains import ToolNotFound
    from merlin.runtime.artifact import llvm_tool
    from merlin.runtime.host_phase import HostProfile, compile_host
    from merlin.runtime.native import rename_phase

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    try:
        objcopy = llvm_tool("llvm-objcopy")
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(str(error))
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    objects, entries = [], []
    for entry, text in (("make_mask", _MASK), ("apply_mask", _SELECT)):
        directory = tmp_path / entry
        directory.mkdir()
        (directory / "source.mlir").write_text(text)
        params = signature(text)
        compiled = compile_host(directory / "source.mlir", directory, len(params), 60,
                                profile=HostProfile(target_triple=triple))
        objects.append(rename_phase(compiled, directory, entry, objcopy))
        entries.append((entry, params))
        # The lowered LLVM stores and loads the mask through byte-strided i1 GEPs.
        assert "-> !llvm.ptr, i1" in (directory / "host.llvm.mlir").read_text()
    regions = [dict(target="host", inputs=["x"], outputs=["mask"]),
               dict(target="host", inputs=["mask", "x"], outputs=["y"])]
    graph = link_regions(regions, ["mask", "y"], lambda _: None, inputs=["x"])
    types = {"x": Param("x", "f32", (5,)), "mask": Param("mask", "i1", (5,)), "y": Param("y", "f32", (5,))}
    driver = static_driver(graph, inputs=["x"], returns=["mask", "y"], types=types, entries=entries)
    assert driver.workspace_bytes == 16 + 32  # five mask bytes and twenty result bytes, each 16-byte aligned
    assert "void apply_mask(const uint8_t *, const float *, float *);" in driver.source
    assert "memmove(outputs[0], scratch + 0u, 5u);" in driver.source
    source = tmp_path / "driver.c"
    source.write_text(driver.source + """
#include <math.h>
int main(void) {
    const float x[5] = {-2.0f, 0.0f, 3.5f, NAN, 1e-30f};
    uint8_t mask[8] = {0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa};
    float y[5] = {0};
    const void *inputs[] = {x};
    void *outputs[] = {mask, y};
    _Alignas(16) unsigned char workspace[48];
    memset(workspace, 0xaa, sizeof workspace);
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace)) return 1;
    const uint8_t want[8] = {0, 0, 1, 0, 1, 0xaa, 0xaa, 0xaa};
    if (memcmp(mask, want, sizeof want)) return 2;
    if (memcmp(workspace, want, 5)) return 3;
    const float expected[5] = {-1.0f, -1.0f, 3.5f, -1.0f, 1e-30f};
    return memcmp(y, expected, sizeof expected) ? 4 : 0;
}
""")
    binary = tmp_path / "driver"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-O2", source, *objects, "-o", binary], check=True)
    subprocess.run([binary], check=True, timeout=30)


def test_checked_workspace_places_live_returns_before_short_lived_slots():
    # A 64-byte ephemeral frame precedes two 32-byte returns that overlap
    # each other. Reusing that first frame whole would consume 96 bytes.
    from merlin.runtime.workspace import workspace_frames

    regions = [dict(target="host", inputs=[], outputs=[name]) for name in ("scratch", "left", "right", "empty")]
    graph = link_regions(regions, ["left", "right", "empty"], lambda _: None, inputs=[])
    types = {name: Param(name, "i8", (size,)) for name, size in
             (("scratch", 64), ("left", 32), ("right", 32), ("empty", 0))}
    before, old_bytes = workspace_frames(graph, types, 16, compact=False)
    after, new_bytes = workspace_frames(graph, types, 16, compact=True)
    assert (old_bytes, new_bytes) == (96, 64)
    assert before["left"] == before["scratch"]
    assert after == {"scratch": 0, "left": 0, "right": 32}
    assert workspace_frames(graph, types, 16, compact=True) == (after, new_bytes)
    driver = static_driver(graph, inputs=[], returns=["left", "right", "empty"], types=types,
                           entries=[(f"phase_{i}", None) for i in range(4)], compact_workspace=True)
    assert driver.workspace_bytes == 64
