"""Validate transfer sequences independently of the choice of target instruction."""

from dataclasses import replace
from itertools import product
from math import prod
from pathlib import Path

import pytest
from xdsl.dialects import llvm
from xdsl.dialects.builtin import ModuleOp, i64

from merlin.compiler.lower.host.builder import FnBuilder
from merlin.compiler.schedule.commands.counted_loops import FnBuilderControlAdapter
from merlin.compiler.semantic.convolution import Window2D
from merlin.compiler.target.common.movement.windows import RowSpan, check_spans, emit_window_spans, window_spans
from merlin.contracts import load_design
from tests.unit.compiler.target.test_counted_convolution import Integers


def test_transfer_across_designs():
    for target in ("gemmini", "mx_gemmini", "atlas"):
        design = load_design(Path("examples/designs") / target / "spec")
        for rows, _, channels in {tuple(m["tile"]) for m in design.software["mappings"].values() if "tile" in m}:
            for window in (
                Window2D((2, 13, 13, 2), (7, 7), stride=(2, 2), padding=(3, 3, 3, 3)),
                Window2D((3, 5, 7, channels + 1), (2, 3), (2, 1), (2, 2), (0, 3, 1, 2)),
                Window2D((3, 2, 1, channels), (1, 1), padding=(1, 1, 2, 0)),
            ):
                total = window.input_shape[0] * prod(window.output_spatial)
                for start in range(0, total, rows):
                    count = min(rows, total - start)
                    for tap in product(*map(range, window.kernel)):
                        last = window.input_shape[3] - 1
                        spans = window_spans(window, start, count, tap, last, 1)
                        check_spans(window, start, count, tap, last, 1, spans)
                        emitted = []

                        def transfer(first, stride, local, length, zero):
                            emitted.append(RowSpan(local - 3, length, None if zero else first, stride))

                        emit_window_spans(window, Integers(), transfer, start=start, rows=count,
                                          tap=tap, channel=last, base=3)
                        assert tuple(emitted) == spans


def test_wrong_padding_gap_and_wrong_pitch_are_rejected():
    w = Window2D((1, 3, 5, 4), (1, 3), padding=(0, 1, 0, 1))
    args = (w, 0, 5, (0, 0), 0, 4)
    pad, data = window_spans(*args)
    for broken in ((replace(pad, first=0), data), (data,), (pad, replace(data, stride=1))):
        with pytest.raises(ValueError):
            check_spans(*args, broken)
    with pytest.raises(ValueError, match="outside"):
        window_spans(w, 14, 2, (0, 0), 0, 4)


def test_dynamic_scanline_splits_lower_to_verified_llvm():
    window = Window2D((2, 13, 13, 2), (7, 7), stride=(2, 2), padding=(3, 3, 3, 3))
    fn = FnBuilder([i64, i64, i64])
    index = FnBuilderControlAdapter(fn)

    def transfer(first, stride, local, length, zero):
        fields = [index.value(v) for v in (first, stride, local, length)]
        fn.add(llvm.CallOp("zero" if zero else "read", *fields))

    row, ky, kx = fn.region.blocks.first.args
    emit_window_spans(window, index, transfer, start=row, rows=16, tap=(ky, kx), channel=0, base=0)
    void = llvm.LLVMVoidType()
    signature = llvm.LLVMFunctionType([i64] * 4, void)
    function = llvm.FuncOp("transfer", llvm.LLVMFunctionType([i64] * 3, void), body=fn.finish())
    module = ModuleOp([llvm.FuncOp("read", signature, linkage=llvm.LinkageAttr("external")),
                       llvm.FuncOp("zero", signature, linkage=llvm.LinkageAttr("external")), function])
    module.verify()
    assert any(op.name == "llvm.cond_br" for op in module.walk())


def test_reduction_across_designs():
    import numpy as np

    from merlin.compiler.target.common.movement.windows import check_reduction_runs, reduction_runs

    for target in ("gemmini", "atlas", "mx_gemmini"):
        design = load_design(Path("examples/designs") / target / "spec")
        widths = {m["tile"][2] for m in design.software["mappings"].values() if "tile" in m}
        assert widths
        for width, dilation in product(widths, ((1, 1), (2, 1), (1, 2))):
            for c in (3, width + 1):
                w = Window2D((2, 7, 9, c), (3, 3), (2, 1), dilation, (0, 2, 2, 1))
                image = np.arange(prod(w.input_shape), dtype=np.int32).reshape(w.input_shape) % 13 - 6
                padded = np.pad(image, ((0, 0), (0, 2), (2, 1), (0, 0)))
                runs = reduction_runs(w, width, padded_shape=padded.shape)
                check_reduction_runs(w, width, runs, padded_shape=padded.shape)
                assert len(runs) == w.channel_partition(width)["contiguous_padded_nhwc_tiles"]
                weights = np.arange(9 * c, dtype=np.int32) % 11 - 5
                for b, y, x in np.ndindex(2, *w.output_spatial):
                    start = ((b * padded.shape[1] + y * 2) * padded.shape[2] + x) * c
                    patch = padded[b, y*2:y*2+3*dilation[0]:dilation[0], x:x+3*dilation[1]:dilation[1]]
                    actual = sum(padded.flat[start+r.input_delta:start+r.input_delta+r.depth]
                                 @ weights[r.weight_row:r.weight_row+r.depth] for r in runs)
                    assert actual == patch.flatten() @ weights
                bad = (replace(runs[0], input_delta=1), *runs[1:])
                with pytest.raises(ValueError, match="different input"):
                    check_reduction_runs(w, width, bad, padded_shape=padded.shape)
                with pytest.raises(ValueError, match="padded"):
                    reduction_runs(w, width, padded_shape=w.input_shape)
