"""Whole convolutions as command schedules: on Gemmini, on units that do not exist, and with one thing wrong."""

import re
import shutil
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from merlin.compiler.discovery.convolution_window import Convolution
from merlin.compiler.lower.checks import APART, check_schedules, issued
from merlin.compiler.lower.device_commands import admit_form, select
from merlin.compiler.schedule.commands.ir import Const, evaluate, instances
from merlin.compiler.schedule.commands.primitives import _map_calls
from merlin.compiler.semantic.convolution import Window2D
from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules
from merlin.compiler.target.systolic.dense.passes import overlap_loads, reuse_array, reuse_operands, widen_loads
from merlin.compiler.target.systolic.dense.products import ScheduleRefused
from merlin.compiler.target.systolic.dense.windows import QUEUED, plan_window
from merlin.contracts import load_design
from merlin.contracts.authored import _load_bundled
from merlin.contracts.numerics.readout import GroupedScale
from merlin.oot.repository.forms import parse_form
from merlin.oot.repository.scaffold import COMMAND_FORMS
from merlin.verification.command_stream import check
from merlin.verification.schedule import ScheduleError

SPEC = Path(__file__).resolve().parents[4] / "examples" / "designs" / "gemmini" / "spec"
GEMMINI = load_design(SPEC)
WINDOWS = {
    "same": Window2D((1, 5, 6, 18), (3, 3), padding=(1, 1, 1, 1)),
    "strided": Window2D((2, 7, 6, 5), (3, 2), (2, 2), padding=(1, 0, 1, 1)),
    "dilated": Window2D((1, 6, 9, 9), (2, 3), (1, 2), (3, 2), (0, 2, 1, 2)),
    "shallow": Window2D((1, 7, 11, 3), (3, 7), (2, 2), padding=(1, 3, 1, 2)),
    "one-tap": Window2D((1, 9, 9, 20), (1, 1), (2, 2)),
    "product": Window2D((1, 1, 37, 40), (1, 1)),
}


def unit(edge, operand_rows, sum_rows):
    """Gemmini's own description of another array with other memories, instructions included."""
    with TemporaryDirectory() as folder:
        spec = Path(shutil.copytree(SPEC, Path(folder) / "gemmini" / "spec", ignore=shutil.ignore_patterns("__pycache__")))
        text = (spec / "config.py").read_text()
        for name, value in (("mesh_dim", edge), ("scratchpad_bytes", operand_rows * edge), ("accumulator_bytes", sum_rows * edge * 4)):
            text, found = re.subn(rf"(?m)^    {name}: int = .*$", f"    {name}: int = {value}", text)
            assert found == 1
        (spec / "config.py").write_text(text)
        return _load_bundled(spec)


UNITS = {"gemmini": GEMMINI, "small": unit(8, 512, 32), "middle": unit(8, 2048, 512)}


def planned(window, design=GEMMINI, filters=21, **options):
    return plan_window(Convolution(window, None, None, None, None, filters, False), design, **options)


@pytest.mark.parametrize("design", UNITS.values(), ids=UNITS)
@pytest.mark.parametrize("window", WINDOWS.values(), ids=WINDOWS)
def test_each_window_is_computed_on_each_unit(window, design):
    for options in ({}, {"bias": True, "scale": 0.5, "relu": True}):
        schedule = planned(window, design, **options)
        text = print_schedules({"p": schedule})
        assert check_schedules(text, text, design)["p"]["commands"] == sum(1 for _ in instances(schedule))


@pytest.mark.parametrize("window", WINDOWS.values(), ids=WINDOWS)
def test_the_default_passes_keep_the_same_products(window):
    text = print_schedules({"p": planned(window, filters=40, bias=True, scale=0.5)})
    for rewrite in (reuse_operands, reuse_array, widen_loads, overlap_loads):
        rewritten = rewrite(text, GEMMINI)
        check_schedules(text, rewritten, GEMMINI)
        text = rewritten


def test_a_large_product_loads_its_weights_once_in_wide_rows():
    schedule = planned(Window2D((1, 1, 16, 2048), (1, 1)), filters=512)
    assert Counter(evaluate(dict(call.args)["cols"], env) for call, env in instances(schedule)
                   if call.instr == "weight_load") == {64: 2048 // 16 * 512 // 64}


@pytest.mark.parametrize("window, filters", [
    (Window2D((1, 1, 400, 64), (1, 1)), 64),                          # each block loads its own pixels
    (Window2D((1, 14, 14, 32), (3, 3), padding=(1, 1, 1, 1)), 256),   # blocks of filters share them
])
def test_a_block_computes_while_its_neighbours_are_stored_and_loaded(window, filters):
    text = print_schedules({"p": planned(window, filters=filters, bias=True, scale=0.5)})
    check_schedules(None, text, GEMMINI)
    products = "".join("." if call.instr.startswith(("preload", "compute")) else "t"
                       for call, _ in instances(read_schedules(text)["p"])).strip("t")
    assert max(map(len, products.split("."))) <= QUEUED


@pytest.mark.parametrize("form", COMMAND_FORMS)
def test_the_design_runs_every_form_a_generated_compiler_accepts(form):
    admit_form(GEMMINI, parse_form(form))


def test_one_store_writes_neighbouring_filter_tiles():
    schedule = planned(WINDOWS["product"], filters=64, scale=0.5)
    text = print_schedules({"p": schedule})
    check_schedules(None, text, GEMMINI)
    names = [call.instr for call, _ in instances(select(schedule, GEMMINI))]
    assert names.count("MVOUT.mvout") == 3   # 37 rows of 64 columns

    def lower(call):
        rows = dict(call.args) | ({"accumulator_row": Const(1)} if call.instr == "store_scaled" else {})
        return replace(call, args=tuple(rows.items()))

    with pytest.raises(ScheduleError, match="stores a row of something else"):
        check_schedules(None, print_schedules({"p": replace(schedule, body=_map_calls(schedule.body, lower))}), GEMMINI)


def test_each_group_of_columns_keeps_its_own_scale():
    scale = GroupedScale(16, (0.5, 0.25, 0.5))
    schedule = planned(WINDOWS["same"], filters=40, bias=True, scale=scale)
    text = print_schedules({"p": schedule})
    readout = check_schedules(None, text, GEMMINI)["p"]["readout"]["scale_bits"]
    assert len(readout) == 40 and readout[0] == readout[39] != readout[16]
    names = [call.instr for call, _ in instances(select(schedule, GEMMINI))]
    assert names.count("CONFIG.store") == names.count("MVOUT.mvout")  # the scale is set again for every store
    with pytest.raises(ScheduleRefused, match="one store takes one scale"):
        planned(WINDOWS["same"], filters=40, scale=GroupedScale(8, (0.5, 0.25, 0.5, 0.25, 0.5)))


def edited(schedule, name, change):
    """The schedule written out command by command, with the first ``name`` changed."""
    text = print_schedules({"p": schedule})
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if f'instruction = "{name}"' in line)
    lines[at:at + 1] = change(lines[at])
    return "\n".join(lines)


@pytest.mark.parametrize("text, reason", [
    (lambda s: edited(s, "bias_load", lambda line: []), "adds to a row of something else"),
    (lambda s: edited(s, "compute_resident", lambda line: []), "the product does not follow"),
    (lambda s: print_schedules({"p": replace(s, window=(3, 3, 1, 1, 1, 1, 0, 1, 2, 1))}), "stores a row of something else|no output reads|adds to a row of something else"),
    (lambda s: print_schedules({"p": replace(s, window=(2, 3, *s.window[2:]))}), "not those of one matrix product"),
])
def test_a_schedule_of_another_window_is_refused(text, reason):
    schedule = planned(WINDOWS["same"], bias=True)
    with pytest.raises(ScheduleError, match=reason):
        check_schedules(None, text(schedule), GEMMINI)


def test_an_array_with_rows_wider_than_the_data_mover_is_refused():
    software = deepcopy(GEMMINI.software)
    software["transfers"]["dma"]["store"]["max_row_bytes"] = 32
    with pytest.raises(ScheduleRefused, match="data mover cannot take one accumulator row"):
        planned(WINDOWS["same"], replace(GEMMINI, software=software))


def test_an_output_without_pixels_needs_a_bias():
    window = Window2D((1, 2, 2, 4), (1, 1), padding=(1, 1, 1, 1))
    with pytest.raises(ScheduleRefused, match="reads no pixel"):
        planned(window)
    check_schedules(None, print_schedules({"p": planned(window, bias=True)}), GEMMINI)


def test_the_window_survives_printing_and_a_pass_cannot_change_it():
    text = print_schedules({"p": planned(WINDOWS["strided"])})
    assert print_schedules(read_schedules(text)) == text
    other = print_schedules({"p": planned(Window2D((2, 7, 6, 5), (3, 2), (2, 2), padding=(0, 0, 2, 1)))})
    with pytest.raises(ScheduleError, match="changed which products"):
        check_schedules(text, other, GEMMINI)


def test_a_window_row_of_a_shallow_image_is_one_deep_tap():
    patches = planned(Window2D((1, 32, 32, 3), (16, 16), (16, 16)), filters=64)
    products = sum(1 for call, _ in instances(patches) if call.instr.startswith("compute"))
    assert products == 2 * 16 * 3 * 4  # rows of patches, rows of the window, tiles of its 48 bytes, tiles of filters
    check_schedules(None, print_schedules({"p": patches}), GEMMINI)
    dilated = replace(patches, window=(*patches.window[:5], 2, *patches.window[6:]))
    with pytest.raises(ScheduleError):
        check_schedules(None, print_schedules({"p": dilated}), GEMMINI)


@pytest.mark.parametrize("name", ["same", "strided", "dilated", "shallow"])
def test_the_emitted_instructions_add_every_pixel_under_every_tap_once(name):
    window, filters = WINDOWS[name], 17
    schedule = planned(window, filters=filters, bias=True)
    batch, height, width, channels = window.input_shape
    (kh, kw), (rows, columns) = window.kernel, window.output_spatial

    def required(position, column):
        terms = Counter({(("bias", 0, column),): 1})
        (image, row), at = divmod(position // columns, rows), position % columns
        for tap in range(kh * kw):
            y = row * window.stride[0] + tap // kw * window.dilation[0] - window.padding[0]
            x = at * window.stride[1] + tap % kw * window.dilation[1] - window.padding[1]
            if 0 <= y < height and 0 <= x < width:
                terms.update(tuple(sorted((("lhs", (image * height + y) * width + x, k), ("rhs", tap * channels + k, column)),
                                          key=repr)) for k in range(channels))
        return terms

    shapes = {"lhs": (batch * height * width, channels), "rhs": (kh * kw * channels, filters), "bias": (1, filters),
              "output": (batch * rows * columns, filters)}
    *inputs, output = ({"name": tensor, "address": at * APART, "bytes": 1 if tensor in ("lhs", "rhs") else 4, "shape": shape}
                       for at, (tensor, shape) in enumerate(shapes.items(), 1))
    check(GEMMINI, issued(schedule, GEMMINI), inputs, output, required)
