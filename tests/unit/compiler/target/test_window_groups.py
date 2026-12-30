"""Direct NHWC reads, shared inputs, and ordered reductions with zero padding."""

from collections import Counter
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.semantic.convolution import Window2D
from merlin.compiler.semantic.panels import Panel
from merlin.compiler.target.common.movement.window_groups import (
    check_window_steps, emit_window_group, window_panels, window_steps,
)
from merlin.contracts import load_design


def design(name):
    return load_design(Path("examples/designs") / name / "spec")


def test_window_steps_transfer():
    """Every real mapping supplies a geometry. Arithmetic eligibility is checked separately."""
    for target in ("gemmini", "mx_gemmini", "atlas"):
        for spec in design(target).software["mappings"].values():
            m, _, k = spec["tile"]
            for dilation in ((1, 1), (2, 1), (1, 2)):
                for channels in (3, k + 1):
                    window = Window2D((2, 6, 8, channels), (3, 3), (2, 1), dilation, (2, 2, 1, 0))
                    rows = 2 * prod(window.output_spatial)
                    steps = window_steps(window, 0, rows, m, k)
                    check_window_steps(window, 0, rows, m, k, steps)
                    head = steps[0]
                    first, *others = head.inputs[0]
                    wrong = replace(first, first=0 if first.first is None else first.first + 1)
                    bad = replace(head, inputs=((wrong, *others), *head.inputs[1:]))
                    with pytest.raises(ValueError, match="source or padding"):
                        check_window_steps(window, 0, rows, m, k, (bad, *steps[1:]))
                    with pytest.raises(ValueError, match="weight interval"):
                        check_window_steps(window, 0, rows, m, k, steps[1:])
                    with pytest.raises(ValueError, match="incomplete window depth"):
                        check_window_steps(window, 0, rows, m, k, steps[:-1])


def test_arbitrary_tiles_and_partial_groups_follow_scalar_indexing():
    """Change the tile geometry independently of any accelerator or application."""
    import random

    rng = random.Random(73)
    packed = split = False
    for _ in range(96):
        m, k = rng.randint(1, 23), rng.randint(1, 27)
        channels = rng.choice((1, max(1, k - 1), k, k + 1, 2 * k + 3))
        kh, kw = rng.randint(1, 5), rng.randint(1, 6)
        dy, dx = rng.randint(1, 3), rng.randint(1, 3)
        height = (kh - 1) * dy + rng.randint(1, 11)
        width = (kw - 1) * dx + rng.randint(1, 13)
        batch = rng.randint(1, 3)
        window = Window2D((batch, height, width, channels), (kh, kw),
                          (rng.randint(1, 4), rng.randint(1, 4)), (dy, dx),
                          tuple(rng.randint(0, 4) for _ in range(4)))
        total = batch * prod(window.output_spatial)
        start = rng.randrange(total)
        rows = rng.randint(1, min(3 * m, total - start))
        steps = window_steps(window, start, rows, m, k)
        check_window_steps(window, start, rows, m, k, steps)
        separate = kh * kw * -(-channels // k)
        assert len(steps) <= separate
        if dx > 1:
            assert len(steps) == separate
        packed |= len(steps) < separate
        split |= any(0 < step.depth < k for step in steps)
    assert packed and split


def execute(target, mapping, window, image, weights, panel):
    """Interpret the callbacks with independent storage and check each output is written once."""
    visits = Counter()
    m, n, k = target.software["mappings"][mapping]["tile"]
    filters = weights.shape[3]
    source, coefficients = image.ravel(), weights.reshape(-1, filters)
    output = np.zeros((window.input_shape[0] * prod(window.output_spatial), filters), dtype=np.int32)
    written = np.zeros_like(output)
    lhs = np.empty((panel.rows, m, k), dtype=np.int32)
    sums = {}
    rhs = None

    def lower(kind, *args):
        nonlocal rhs
        visits[kind] += 1
        if kind == "input":
            i, span, depth = args
            for row in range(span.rows):
                data = 0
                if span.first is not None:
                    first = span.first + span.stride * row
                    data = source[first:first + depth]
                    visits["input_bytes"] += depth
                lhs[i, span.local + row, :depth] = data
        elif kind == "weight":
            start, col, depth, width = args
            rhs = coefficients[start:start + depth, col:col + width].astype(np.int32)
            visits["weight_bytes"] += depth * width
        elif kind == "product":
            i, slot, height, width, depth, first = args
            assert first == (slot not in sums)
            assert rhs.shape == (depth, width)
            sums[slot] = sums.get(slot, 0) + lhs[i, :height, :depth] @ rhs
        else:
            assert kind == "store"
            slot, row, col, height, width = args
            output[row:row + height, col:col + width] = sums.pop(slot)
            written[row:row + height, col:col + width] += 1

    emit_window_group(target, mapping, window, filters, panel, lower)
    assert not sums and np.all(written == 1)
    return output, visits


def test_convolution_matches_pytorch_across_groups():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    target = design("gemmini")
    mapping, = target.software["mappings"]
    tile_m = target.software["mappings"][mapping]["tile"][0]
    rng = np.random.default_rng(27)
    for w in (
        Window2D((1, 48, 48, 3), (7, 7), (2, 2), padding=(3, 3, 3, 3)),
        Window2D((2, 9, 14, 5), (2, 4), (1, 2), (2, 1), (2, 0, 3, 2)),
        Window2D((2, 4, 3, 17), (2, 2), dilation=(1, 2), padding=(0, 2, 1, 1)),
    ):
        x = rng.integers(-128, 128, size=w.input_shape, dtype=np.int8)
        weights = rng.integers(-128, 128, size=(*w.kernel, w.input_shape[3], 35), dtype=np.int8)
        top, left, bottom, right = w.padding
        # PyTorch CPU has no dilated Int kernel. These integer sums are exact in binary64.
        assert prod(w.kernel) * w.input_shape[3] * 128**2 < 2**53
        padded = F.pad(torch.from_numpy(x).double().permute(0, 3, 1, 2), (left, right, top, bottom))
        expected = F.conv2d(padded, torch.from_numpy(weights).double().permute(3, 2, 0, 1),
                            stride=w.stride, dilation=w.dilation).permute(0, 2, 3, 1).reshape(-1, 35)
        for panel in (*window_panels(target, mapping, w, 35), Panel(1, 1)):
            actual, counts = execute(target, mapping, w, x, weights, panel)
            np.testing.assert_array_equal(actual, expected)
            assert counts["weight_bytes"] == weights.size * x.shape[0] * -(-prod(w.output_spatial) // (panel.rows * tile_m))


def test_changed_resources_and_unproved_arithmetic_refuse_before_issue():
    target = design("gemmini")
    mapping, = target.software["mappings"]
    w = Window2D((1, 15, 15, 3), (3, 3))
    rows = target.memory(target.software["mappings"][mapping]["result_storage"])["rows"]
    tile_m, tile_n, _ = target.software["mappings"][mapping]["tile"]
    memory = target.memory(target.software["mappings"][mapping]["result_storage"])
    reserved = rows - tile_m * -(-tile_n // memory["row_elements"])
    limited = window_panels(target, mapping, w, 32, reserved_results=reserved)
    assert limited == (Panel(1, 1),)
    with pytest.raises(ValueError, match="available storage"):
        emit_window_group(target, mapping, w, 32, Panel(2, 1), pytest.fail, reserved_results=reserved)
    with pytest.raises(ValueError, match="insufficient"):
        window_panels(target, mapping, w, 32, reserved_inputs=1 << 24)
    for name in ("atlas", "mx_gemmini"):
        other = design(name)
        for key in other.software["mappings"]:
            with pytest.raises(ValueError, match="exact signed dot"):
                window_panels(other, key, w, 32)
