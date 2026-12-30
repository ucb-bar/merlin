"""Prove a repeated fragment width from the actual loop step, independently of the ISA."""

from pathlib import Path

import pytest

from merlin import library
from merlin.compiler.frontend.ir import parse_stage
from merlin.compiler.target.common.entries import apply
from merlin.contracts import load_design


def reduction(segment, width, *, end=None):
    return f'''module {{
  llvm.func @issue(i32, i32)
  llvm.func @walk() {{
    %start = llvm.mlir.constant(0 : i32) : i32
    %segment = llvm.mlir.constant({segment} : i32) : i32
    %width = llvm.mlir.constant({width} : i32) : i32
    %bound = llvm.mlir.constant({end or segment * 3} : i32) : i32
    llvm.br ^loop(%start : i32)
  ^loop(%index: i32):
    %offset = llvm.srem %index, %segment : i32
    %remaining = llvm.sub %segment, %offset : i32
    %short = llvm.icmp "slt" %remaining, %width : i32
    %step = llvm.select %short, %remaining, %width : i1, i32
    %ordinal = llvm.sdiv %index, %width : i32
    llvm.call @issue(%ordinal, %step) : (i32, i32) -> ()
    %next = llvm.add %index, %step : i32
    %more = llvm.icmp "slt" %next, %bound : i32
    llvm.cond_br %more, ^loop(%next : i32), ^done
  ^done:
    llvm.return
  }}
}}'''


def test_regular_steps_transfer():
    for name in ("gemmini", "mx_gemmini"):
        design = load_design(Path("examples/designs") / name / "spec")
        width = max(mapping["tile"][2] for mapping in design.software["mappings"].values() if "tile" in mapping)
        source = reduction(width * 5, width)
        key = "loops.regular_steps"
        changed = apply(key, source, design)
        assert library.judge(key, source, changed, design) == {"changed": True}
        assert apply(key, changed, design) == changed
        ops = [op.name for op in parse_stage(changed).walk()]
        assert ops.count("llvm.call") == 1 and "llvm.lshr" in ops
        assert not {"llvm.select", "llvm.sdiv", "llvm.srem"} & set(ops)
        with pytest.raises(ValueError, match="unexpected change"):
            library.judge(key, source, changed.replace("issue", "other"), design)


@pytest.mark.parametrize("segment,width,end", [(6, 8, 24), (18, 8, 54), (32, 8, 23), (64, 8, 1 << 30)])
def test_partial_segments_and_unbounded_analysis_keep_the_original_loop(segment, width, end):
    source = reduction(segment, width, end=end)
    assert apply("loops.regular_steps", source, None) == source
