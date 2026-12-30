import re
import shutil
import subprocess

import pytest

from tests.assertions import raises

from merlin.runtime.abi import POINTER_LIST_ABI, Param, signature
from merlin.runtime.artifact import link_input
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
    with raises(ValueError, contains=('phase', 'signature')):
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
    assert driver.workspace_bytes == 16  # all empty slots share a block
    source = tmp_path / "driver.c"
    source.write_text(driver.source)
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-fsyntax-only", source], check=True)


@pytest.mark.parametrize("target", ["device", "host"])
def test_pointer_lists_stay_out_of_the_host_stack(tmp_path, target):
    """One callback splits an input into 768 tiles, and one region maps them to 1,536 results, 2,304 pointers in one call."""
    cc = shutil.which("gcc")
    if cc is None:
        pytest.skip("GCC is required for -fstack-usage")
    tiles = [f"tile{i}" for i in range(768)]
    results = [f"result{i}" for i in range(1536)]
    regions = [dict(target="device", inputs=["input"], outputs=tiles), dict(target=target, inputs=tiles, outputs=results)]
    graph = link_regions(regions, ["result0"], lambda _: None, inputs=["input"])
    types = {slot: Param(slot, "i32", (4,)) for slot in ("input", *tiles, *results)}
    params = [Param(slot, "i32", (4,), output=slot in results) for slot in (*tiles, *results)]
    driver = static_driver(graph, inputs=["input"], returns=["result0"], types=types,
                           entries=[("split", None), ("map", params if target == "host" else None)],
                           pointer_lists=True)
    source = tmp_path / "driver.c"
    source.write_text(driver.source.replace("static int merlin_forward(", "int merlin_forward("))
    subprocess.run([cc, "-std=c11", "-Os", "-ffunction-sections", "-fdata-sections", "-fstack-usage", "-c", source],
                   cwd=tmp_path, check=True)
    rows = [line.split("\t")[:2] for line in (tmp_path / "driver.su").read_text().splitlines()]
    # A deploy measures its own compiler's frames against the platform's stack. This holds the form of the driver.
    assert sum(int(size) for _, size in rows) < 512
    assert driver.workspace_bytes == (16 + 8) * (768 + 1536)


def test_a_workspace_beyond_the_offsets_of_a_pointer_list_is_refused():
    graph = link_regions([dict(target="device", inputs=["x"], outputs=["y"])], ["y"], lambda _: None, inputs=["x"])
    types = {"x": Param("x", "i8", (1,)), "y": Param("y", "i8", (1 << 32,))}
    with raises(ValueError, contains=("32-bit offsets",)):
        static_driver(graph, inputs=["x"], returns=["y"], types=types, entries=[("fill", None)])


def test_static_driver_refuses_a_null_pointer_in_any_place(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    names = [f"x{i}" for i in range(5000)]
    graph = link_regions([dict(target="device", inputs=names, outputs=["y"])], ["y"], lambda _: None, inputs=names)
    types = {slot: Param(slot, "i8", (1,)) for slot in (*names, "y")}
    driver = static_driver(graph, inputs=names, returns=["y"], types=types, entries=[("call", None)])
    source = tmp_path / "null.c"
    source.write_text(driver.source + f"""
static int calls;
int call(void *context, const void *const *inputs, void *const *outputs) {{
    (void)context; (void)inputs; (void)outputs;
    return ++calls < 0;
}}
int main(void) {{
    static _Alignas(16) unsigned char workspace[{driver.workspace_bytes}];
    static const void *inputs[5000];
    int8_t byte = 0;
    void *outputs[] = {{&byte}};
    for (int i = 0; i < 5000; ++i) inputs[i] = &byte;
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace) || calls != 1) return 1;
    for (int i = 0; i < 5000; ++i) {{
        inputs[i] = NULL;
        if (merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace) != -1) return 2;
        inputs[i] = &byte;
    }}
    if (merlin_forward(NULL, NULL, outputs, workspace, sizeof workspace) != -1) return 3;
    outputs[0] = NULL;
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace) != -1) return 4;
    return calls != 1;
}}
""")
    binary = tmp_path / "null"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", "-O2", source, "-o", binary], check=True)
    subprocess.run([binary], check=True)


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
    # The two pointers of the callback follow them.
    assert driver.workspace_bytes == 32 + 2 * 8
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
    _Alignas(16) unsigned char workspace[48];
    int factor = 3;
    if (merlin_forward(&factor, inputs, outputs, workspace, 47) != -1) return 1;
    factor = -1;
    if (merlin_forward(&factor, inputs, outputs, workspace, 48) != 7) return 2;
    for (int i = 0; i < 4; ++i) if (out[i] != 0) return 3;
    factor = 3;
    if (merlin_forward(&factor, inputs, outputs, workspace, 48) != 0) return 4;
    for (int i = 0; i < 4; ++i) if (out[i] != (input[i] + 2) * factor + 2) return 5;
    return 0;
}
""")
    binary = tmp_path / "mixed"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-O2", source, "-o", binary], check=True)
    subprocess.run([binary], check=True)


def test_a_callback_gets_null_for_each_empty_list(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    regions = [dict(target="device", inputs=["x"], outputs=[]), dict(target="device", inputs=[], outputs=["y"]),
               dict(target="device", inputs=[], outputs=[])]
    graph = link_regions(regions, ["y"], lambda _: None, inputs=["x"])
    types = {slot: Param(slot, "i32", (1,)) for slot in "xy"}
    driver = static_driver(graph, inputs=["x"], returns=["y"], types=types,
                           entries=[("sink", None), ("fill", None), ("sync", None)])
    source = tmp_path / "driver.c"
    source.write_text(driver.source + f"""
static int seen;
int sink(void *context, const void *const *inputs, void *const *outputs) {{
    (void)context;
    if (!inputs || outputs) return 1;
    seen = *(const int32_t *)inputs[0];
    return 0;
}}
int fill(void *context, const void *const *inputs, void *const *outputs) {{
    (void)context;
    if (inputs || !outputs) return 2;
    *(int32_t *)outputs[0] = seen + 1;
    return 0;
}}
int sync(void *context, const void *const *inputs, void *const *outputs) {{
    (void)context;
    return inputs || outputs ? 3 : 0;
}}
int main(void) {{
    int32_t x = 5, y = 0;
    const void *inputs[] = {{&x}};
    void *outputs[] = {{&y}};
    _Alignas(16) unsigned char workspace[{driver.workspace_bytes}];
    int status = merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace);
    return status ? status : y != 6;
}}
""")
    binary = tmp_path / "empty"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", source, "-o", binary], check=True)
    subprocess.run([binary], check=True)


@pytest.mark.parametrize("pointer_lists", [False, True])
def test_only_results_after_the_last_callback_are_written_in_place(tmp_path, pointer_lists):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    regions = [dict(target="host", inputs=["early"], outputs=["first"]),
               dict(target="device", inputs=["first"], outputs=["second"]),
               dict(target="host", inputs=["second", "late"], outputs=["third", "twice"])]
    graph = link_regions(regions, ["first", "second", "third", "twice", "twice"], lambda _: None, inputs=["early", "late"])
    types = {slot: Param(slot, "i32", (4,)) for slot in ("early", "late", "first", "second", "third", "twice")}
    ports = [[types[slot] for slot in region["inputs"]]
             + [Param(slot, "i32", (4,), output=True) for slot in region["outputs"]] for region in regions]
    driver = static_driver(graph, inputs=["early", "late"], returns=["first", "second", "third", "twice", "twice"],
                           types=types, entries=[("copy", ports[0]), ("call", None), ("add", ports[2])],
                           pointer_lists=pointer_lists, results_in_place=True)
    source = tmp_path / "driver.c"
    source.write_text(driver.source + ("""
void copy(void *base, void *const *list) { (void)base; memcpy(list[1], list[0], 16); }
static void sum(const int32_t *a, const int32_t *b, int32_t *c, int32_t *d);
void add(void *base, void *const *list) { (void)base; sum(list[0], list[1], list[2], list[3]); }
""" if pointer_lists else """
void copy(const int32_t *a, int32_t *b) { memcpy(b, a, 16); }
static void sum(const int32_t *a, const int32_t *b, int32_t *c, int32_t *d);
void add(const int32_t *a, const int32_t *b, int32_t *c, int32_t *d) { sum(a, b, c, d); }
""") + f"""
static void sum(const int32_t *a, const int32_t *b, int32_t *c, int32_t *d) {{
    for (int i = 0; i < 4; ++i) {{ c[i] = a[i] + b[3 - i]; d[i] = a[i] - b[i]; }}
}}
int call(void *context, const void *const *inputs, void *const *outputs) {{
    memcpy(outputs[0], inputs[0], 16);
    return *(int *)context;
}}
int main(void) {{
    int32_t early[4] = {{1, 2, 3, 4}}, late[8] = {{10, 20, 30, 40}}, out[5][4] = {{{{0}}}};
    static const int32_t zero[5][4], want[5][4] = {{{{1, 2, 3, 4}}, {{1, 2, 3, 4}}, {{41, 32, 23, 14}},
                                                {{-9, -18, -27, -36}}, {{-9, -18, -27, -36}}}};
    const void *inputs[] = {{early, late}};
    void *outputs[] = {{out[0], out[1], out[2], out[3], out[4]}};
    _Alignas(16) unsigned char workspace[{driver.workspace_bytes}];
    int status = 7;
    // A refused run changes no output.
    if (merlin_forward(&status, inputs, outputs, workspace, sizeof workspace) != 7 || memcmp(out, zero, sizeof out)) return 1;
    status = 0;
    if (merlin_forward(&status, inputs, outputs, workspace, sizeof workspace) || memcmp(out, want, sizeof out)) return 2;
    // The region still reads this input while it writes the output in place.
    outputs[2] = late + 3;
    if (merlin_forward(&status, inputs, outputs, workspace, sizeof workspace) != -1) return 3;
    outputs[2] = workspace;
    if (merlin_forward(&status, inputs, outputs, workspace, sizeof workspace) != -1) return 4;
    // Next to the input is no overlap, and an input that no later call reads may be overwritten.
    outputs[2] = late + 4;
    if (merlin_forward(&status, inputs, outputs, workspace, sizeof workspace) || memcmp(late + 4, want[2], 16)) return 5;
    outputs[2] = early;
    if (merlin_forward(&status, inputs, outputs, workspace, sizeof workspace) || memcmp(early, want[2], 16)) return 6;
    return 0;
}}
""")
    assert re.findall(r"memmove\(outputs\[(\d)\]", driver.source) == ["0", "1", "3", "4"]
    binary = tmp_path / "driver"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-Wall", "-Werror", "-O2", source, "-o", binary], check=True)
    subprocess.run([binary], check=True, timeout=30)


def test_result_in_place_may_not_overlap_an_input_that_the_graph_returns(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    regions = [dict(target="host", inputs=["x"], outputs=["a"]), dict(target="host", inputs=["a"], outputs=["y"])]
    graph = link_regions(regions, ["x", "y"], lambda _: None, inputs=["x"])
    types = {slot: Param(slot, "i32", (4,)) for slot in ("x", "a", "y")}
    native = [Param("source", "i32", (4,)), Param("out", "i32", (4,), output=True)]
    driver = static_driver(graph, inputs=["x"], returns=["x", "y"], types=types, entries=[("add_one", native)] * 2,
                           results_in_place=True)
    source = tmp_path / "returned.c"
    source.write_text(driver.source + f"""
void add_one(const int32_t *a, int32_t *b) {{ for (int i = 0; i < 4; ++i) b[i] = a[i] + 1; }}
int main(void) {{
    int32_t x[4] = {{1, 2, 3, 4}}, out[2][4] = {{{{0}}}};
    static const int32_t want[2][4] = {{{{1, 2, 3, 4}}, {{3, 4, 5, 6}}}};
    const void *inputs[] = {{x}};
    void *outputs[] = {{out[0], x}};
    _Alignas(16) unsigned char workspace[{driver.workspace_bytes}];
    // No call reads x after the first one, but the copy into the first output does.
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace) != -1 || memcmp(x, want[0], 16)) return 1;
    outputs[1] = out[1];
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace) || memcmp(out, want, sizeof out)) return 2;
    return 0;
}}
""")
    binary = tmp_path / "returned"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", "-O2", source, "-o", binary], check=True)
    subprocess.run([binary], check=True, timeout=30)


@pytest.mark.parametrize("results_in_place", [False, True])
def test_a_state_and_its_update_share_one_buffer_unless_results_are_written_in_place(tmp_path, results_in_place):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    graph = link_regions([dict(target="host", inputs=["state", "x"], outputs=["next"])], ["next"], lambda _: None,
                         inputs=["state", "x"])
    types = {slot: Param(slot, "i32", (4,), output=slot == "next") for slot in ("state", "x", "next")}
    driver = static_driver(graph, inputs=["state", "x"], returns=["next"], types=types,
                           entries=[("step", list(types.values()))], results_in_place=results_in_place)
    source = tmp_path / "state.c"
    # The step reads the state again after it wrote a result, so only the copy at the end gives the right one.
    source.write_text(driver.source + f"""
void step(const int32_t *state, const int32_t *x, int32_t *next) {{
    for (int i = 0; i < 4; ++i) next[i] = state[3 - i] + x[i];
}}
int main(void) {{
    int32_t state[4] = {{1, 2, 3, 4}};
    static const int32_t x[4] = {{10, 20, 30, 40}}, kept[4] = {{1, 2, 3, 4}}, want[4] = {{51, 52, 53, 54}};
    const void *inputs[] = {{state, x}};
    void *outputs[] = {{state}};
    _Alignas(16) unsigned char workspace[16];
    int first = merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace);
    if ({int(results_in_place)}) return first != -1 || memcmp(state, kept, 16);
    return first || merlin_forward(NULL, inputs, outputs, workspace, sizeof workspace) || memcmp(state, want, 16);
}}
""")
    binary = tmp_path / "state"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", "-O2", source, "-o", binary], check=True)
    subprocess.run([binary], check=True, timeout=30)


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
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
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


@pytest.mark.parametrize(("recorded", "asked"), [(POINTER_LIST_ABI, "merlin.c"), ("merlin.c", POINTER_LIST_ABI)])
def test_a_region_links_only_as_the_abi_it_records(tmp_path, recorded, asked):
    with raises(ValueError, contains=(f"must declare abi {asked}",)):
        link_input(tmp_path, {"abi": recorded, "stages": [{"level": "llvm", "ir": "host.llvm.mlir"}]},
                   parameter_count=2, abi=asked)


def _tools():
    from merlin.infra.toolchains import ToolNotFound
    from merlin.runtime.artifact import llvm_tool

    try:
        return {name: llvm_tool(name) for name in ("mlir-opt", "mlir-translate", "llc", "llvm-objcopy", "llvm-readobj")}
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")


def _compile_buffers(directory, text, profile, *, listed):
    """Compile bufferized IR in one of the two forms. Return the object and the bytes of its temporary storage."""
    import json

    from xdsl.dialects.memref import MemRef

    from merlin.compiler.frontend import ir
    from merlin.runtime.host_phase import compile_host, list_pointers, place_host_temporaries

    directory.mkdir()
    module = ir.parse(text, dialects=(MemRef,))
    function = ir.entry_function(module)
    if listed:
        list_pointers(function)
    temporary = place_host_temporaries(function)
    module.verify()
    (directory / "host.mlir").write_text(ir.print_generic(module))
    abi = POINTER_LIST_ABI if listed else "merlin.c"
    artifact = compile_host(directory / "host.mlir", directory, len(function.body.block.args), 60, profile=profile, abi=abi)
    assert json.loads((directory / "compile.json").read_text())["abi"] == abi
    return artifact, temporary


def test_a_region_loads_each_pointer_where_it_uses_it(tmp_path):
    """With all loads at the entry, the compiler spills the 512 pointers of these 256 copies."""
    from merlin.runtime.host_phase import HostProfile

    tools, count = _tools(), 256
    arguments = ", ".join(f"%{name}{i}: memref<4xf32>" for name in "xy" for i in range(count))
    copies = "\n".join(f"linalg.copy ins(%x{i} : memref<4xf32>) outs(%y{i} : memref<4xf32>)" for i in range(count))
    text = f"func.func @forward({arguments}) {{\n{copies}\nfunc.return\n}}"
    # The default target is RV64.
    artifact, _ = _compile_buffers(tmp_path / "region", text, HostProfile(object_flags=("-stack-size-section",)), listed=True)
    sizes = subprocess.check_output([tools["llvm-readobj"], "--stack-sizes", artifact], text=True)
    frame, = re.findall(r"Size: (0x[0-9a-fA-F]+)", sizes)
    assert int(frame, 16) < 512


_BUFFERS = """
func.func @forward(%x: memref<4xf32>, %w: memref<4xf32>, %a: memref<4xf32>, %none: memref<0xf32>,
                   %y: memref<4xf32>, %z: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = memref.alloc() : memref<4xf32>
  scf.for %i = %c0 to %c4 step %c1 {
    %l = memref.load %x[%i] : memref<4xf32>
    %r = memref.load %a[%i] : memref<4xf32>
    %d = arith.subf %l, %r : f32
    memref.store %d, %t[%i] : memref<4xf32>
  }
  scf.for %i = %c0 to %c4 step %c1 {
    %l = memref.load %t[%i] : memref<4xf32>
    %r = memref.load %w[%i] : memref<4xf32>
    %d = arith.divf %l, %r : f32
    memref.store %d, %y[%i] : memref<4xf32>
    memref.store %l, %z[%i] : memref<4xf32>
  }
  func.return
}
"""


def test_both_forms_of_a_region_compute_the_same_bytes(tmp_path):
    """The list holds a public input, a constant, a workspace slot, and an empty slot, beside a temporary."""
    from merlin.runtime.host_phase import HostProfile
    from merlin.runtime.native import rename_phase

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler is required")
    tools = _tools()
    profile = HostProfile(target_triple=subprocess.check_output([cc, "-dumpmachine"], text=True).strip())
    regions = [dict(target="device", inputs=["x"], outputs=["a", "none"]),
               dict(target="host", inputs=["x", "w", "a", "none"], outputs=["y", "z"])]
    graph = link_regions(regions, ["y", "z"], lambda _: None, inputs=["x", "w"])
    types = {slot: Param(slot, "f32", (0 if slot == "none" else 4,)) for slot in ("x", "w", "a", "none", "y", "z")}
    params = [Param(slot, *(types[slot].element, types[slot].shape), output=slot in "yz")
              for slot in ("x", "w", "a", "none", "y", "z")]

    def build(name, source, artifact, capacity):
        (tmp_path / f"{name}.c").write_text(source + f"""
#include <stdio.h>
int make(void *context, const void *const *inputs, void *const *outputs) {{
    const float *x = inputs[0];
    float *a = outputs[0];
    for (int i = 0; i < 4; ++i) a[i] = 3 * x[i] + 1;
    return !outputs[1];
}}
int main(void) {{
    static const float x[4] = {{-2.0f, 0.5f, 3.0f, 7.0f}}, w[4] = {{3.0f, -7.0f, 11.0f, 0.1f}};
    float out[2][4];
    const void *inputs[] = {{x, w}};
    void *outputs[] = {{out[0], out[1]}};
    _Alignas(64) static unsigned char workspace[{capacity}];
    if (merlin_forward(NULL, inputs, outputs, workspace, {capacity - 1}) != -1) return 1;
    if (merlin_forward(NULL, inputs, outputs, workspace, {capacity})) return 2;
    return fwrite(out, sizeof out, 1, stdout) != 1;
}}
""")
        subprocess.run([cc, "-std=c11", "-O2", tmp_path / f"{name}.c", artifact, "-o", tmp_path / name], check=True)
        return subprocess.check_output([tmp_path / name], timeout=30)

    outputs = {}
    for name, listed in (("typed", False), ("listed", True)):
        artifact, temporary = _compile_buffers(tmp_path / f"{name}-region", _BUFFERS, profile, listed=listed)
        assert temporary == 16
        artifact = rename_phase(artifact, tmp_path / f"{name}-region", "phase", tools["llvm-objcopy"])
        driver = static_driver(graph, inputs=["x", "w"], returns=["y", "z"], types=types,
                               entries=[("make", None), ("phase", params)], host_temporaries={"phase": temporary},
                               pointer_lists=listed)
        outputs[name] = build(name, driver.source, artifact, driver.workspace_bytes)
    assert outputs["listed"] == outputs["typed"]

    # Two swapped entries of the region's table, the input and the constant, must show in the bytes.
    assert driver.source.count("{1u, 3u, ") == 1
    swapped = build("swapped", driver.source.replace("{1u, 3u, ", "{3u, 1u, "), artifact, driver.workspace_bytes)
    assert swapped != outputs["typed"]
