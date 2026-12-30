"""Tagged DMA legality from native MLIR's generic operation format."""

import pytest

from merlin.compiler.frontend.ir import op_name
from merlin.compiler.schedule.dma import lower_host, parse_native_dma, verify
from merlin.compiler.schedule.dma_pipeline import overlap_transfers


START = '''"memref.dma_start"(%a, %offset, %tile, %zero, %count, %tag, %zero)
        : (memref<8xi32>, index, memref<4xi32, 1>, index, index, memref<1xi32>, index) -> ()'''
WAIT = '''"memref.dma_wait"(%tag, %zero, %count)
        : (memref<1xi32>, index, index) -> ()'''
READ = '%value = "memref.load"(%tile, %zero) : (memref<4xi32, 1>, index) -> i32'
WRITE_SOURCE = "memref.store %datum, %a[%offset] : memref<8xi32>"


def _program(body, *, offset=4):
    return parse_native_dma(f"""module {{
      func.func @forward(%a: memref<8xi32>, %out: memref<8xi32>) {{
        %tile = memref.alloc() : memref<4xi32, 1>
        %tag = memref.alloc() : memref<1xi32>
        %zero = arith.constant 0 : index
        %count = arith.constant 4 : index
        %offset = arith.constant {offset} : index
        %datum = arith.constant 23 : i32
        {body}
        memref.dealloc %tag : memref<1xi32>
        memref.dealloc %tile : memref<4xi32, 1>
        return
      }}
    }}""")


def test_dma_reports_bound_byte_spans_and_realizes_a_native_copy():
    module = _program(f"{START}\n{WAIT}\n{READ}\nmemref.store %value, %out[%zero] : memref<8xi32>")
    lowered, proof = lower_host(module, external_buffers_disjoint=True)
    assert [item["op"] for item in proof["events"]] == ["start", "wait"]
    assert proof["events"][0]["source"] == {"buffer": 0, "first_byte": 16, "end_byte": 32}
    assert proof["events"][0]["destination"] == {"buffer": 2, "first_byte": 0, "end_byte": 16}
    assert proof["peak_pending"] == 1 and proof["scalar_loads"] == proof["scalar_stores"] == 1
    operations = [op_name(op) for op in lowered.walk()]
    assert operations.count("scf.for") == operations.count("memref.alloc") == 1
    assert not {"memref.dma_start", "memref.dma_wait"} & set(operations)
    assert "memref.dma_start" in [op_name(op) for op in module.walk()]


@pytest.mark.parametrize(("body", "offset", "reason"), [
    (f"{START}\n{READ}\n{WAIT}", 4, "outstanding DMA"),
    (f"{START}\n{WRITE_SOURCE}\n{WAIT}", 4, "outstanding DMA"),
    (f"{START}\n{START}\n{WAIT}", 4, "live completion tag"),
    (f"{START}\n{WAIT.replace('%count', '%offset')}", 0, "wait length"),
    (f"{WAIT}\n{START}", 4, "matching live tag"),
    (f"{START}\n{WAIT}", 5, "allocated contiguous range"),
    (START, 4, "outstanding DMA"),
])
def test_dma_refuses_unverified_source_and_tag_effects(body, offset, reason):
    with pytest.raises(ValueError, match=reason):
        lower_host(_program(body, offset=offset), external_buffers_disjoint=True)


def test_dma_refuses_unknown_alias_and_an_exhausted_budget():
    module = _program(f"{START}\n{WAIT}")
    with pytest.raises(ValueError, match="disjoint caller buffers"):
        verify(module)
    with pytest.raises(ValueError, match="operation budget"):
        verify(module, external_buffers_disjoint=True, max_operations=3)


def test_dma_refuses_unknown_effect_metadata():
    from xdsl.dialects.builtin import UnitAttr

    module = _program(f"{START}\n{WAIT}")
    start = next(op for op in module.walk() if op_name(op) == "memref.dma_start")
    start.attributes["target.unmodeled_effect"] = UnitAttr()
    with pytest.raises(ValueError, match="no extra metadata"):
        lower_host(module, external_buffers_disjoint=True)


def test_dma_budget_also_bounds_pending_transfer_checks():
    # Reading the immutable source is legal while DMA reads it, but checking
    # that overlap still consumes the same finite verification budget.
    read_source = '%value = "memref.load"(%a, %offset) : (memref<8xi32>, index) -> i32'
    module = _program(f"{START}\n{read_source}\n{WAIT}")
    report = verify(module, external_buffers_disjoint=True)
    assert report["hazard_tests"] == 1
    with pytest.raises(ValueError, match="operation budget"):
        verify(module, external_buffers_disjoint=True, max_operations=report["operations_checked"])


def test_dma_cannot_publish_uninitialized_private_storage():
    publish = '''"memref.dma_start"(%tile, %zero, %out, %offset, %count, %tag, %zero)
        : (memref<4xi32, 1>, index, memref<8xi32>, index, index, memref<1xi32>, index) -> ()'''
    with pytest.raises(ValueError, match="before the full range is initialized"):
        verify(_program(f"{publish}\n{WAIT}"), external_buffers_disjoint=True)

    partial = (
        '%one = arith.constant 1 : index\n'
        'memref.store %datum, %tile[%zero] : memref<4xi32, 1>\n'
        'memref.store %datum, %tile[%one] : memref<4xi32, 1>'
    )
    with pytest.raises(ValueError, match="before the full range is initialized"):
        verify(_program(f"{partial}\n{publish}\n{WAIT}"), external_buffers_disjoint=True)

    complete = _program(f"{START}\n{WAIT}\n{publish}\n{WAIT}")
    proof = verify(complete, external_buffers_disjoint=True)
    assert proof["transfers"] == 2
    assert proof["initialization_checks"] == 1


@pytest.mark.parametrize("writes_next_source", [False, True])
def test_dma_overlap_preserves_interleaved_scalar_calculation(writes_next_source):
    store = ("memref.store %value, %a[%second] : memref<8xi32>" if writes_next_source
             else "memref.store %value, %out[%zero] : memref<8xi32>")
    second = START.replace("%offset", "%second").replace("%tile,", "%next_tile,").replace("%tag,", "%next_tag,")
    next_wait = WAIT.replace("%tag,", "%next_tag,")
    module = _program(f"""
        %next_tile = memref.alloc() : memref<4xi32, 1>
        %next_tag = memref.alloc() : memref<1xi32>
        %one = arith.constant 1 : index
        scf.for %i = %zero to %one step %one {{
          {START}
          {WAIT}
          {READ.replace('%value', '%loaded')}
          %second = arith.addi %zero, %i : index
          %value = arith.addi %loaded, %datum : i32
          {store}
          {second}
          {next_wait}
        }}
        memref.dealloc %next_tile : memref<4xi32, 1>
        memref.dealloc %next_tag : memref<1xi32>
    """)
    kwargs = dict(external_buffers_disjoint=True, max_operations=1_000)
    trial, decision = overlap_transfers(module, **kwargs)
    assert decision["status"] == ("unchanged" if writes_next_source else "applied")
    if writes_next_source:
        assert "outstanding DMA transfer" in decision["reason"]
        assert trial is module
    proof = verify(trial, **kwargs)
    assert proof["peak_pending"] == (1 if writes_next_source else 2)
    assert proof["scalar_loads"] == proof["scalar_stores"] == 1


def test_dma_overlap_checks_later_choices_after_a_hazard():
    second = START.replace("%offset", "%zero").replace("%tile,", "%later_tile,").replace("%tag,", "%later_tag,")
    third = START.replace("%tile,", "%last_tile,").replace("%tag,", "%last_tag,")
    module = _program(f"""
        %later_tile = memref.alloc() : memref<4xi32, 1>
        %last_tile = memref.alloc() : memref<4xi32, 1>
        %later_tag = memref.alloc() : memref<1xi32>
        %last_tag = memref.alloc() : memref<1xi32>
        %one = arith.constant 1 : index
        scf.for %i = %zero to %one step %one {{
          {START}
          {WAIT}
          memref.store %datum, %a[%zero] : memref<8xi32>
          {second}
          {WAIT.replace('%tag', '%later_tag')}
          {third}
          {WAIT.replace('%tag', '%last_tag')}
        }}
        memref.dealloc %later_tag : memref<1xi32>
        memref.dealloc %last_tag : memref<1xi32>
        memref.dealloc %later_tile : memref<4xi32, 1>
        memref.dealloc %last_tile : memref<4xi32, 1>
    """)
    bounds = dict(external_buffers_disjoint=True, max_operations=1_000)
    unchanged, limited = overlap_transfers(module, max_candidates=1, **bounds)
    assert unchanged is module and limited["candidate_budget_exhausted"]
    improved, decision = overlap_transfers(module, **bounds)
    assert decision["status"] == "applied" and decision["candidates_checked"] == 2
    assert "outstanding DMA transfer" in decision["refusals"][0]
    proof = verify(improved, **bounds)
    assert proof["transfers"] == 3 and proof["peak_pending"] == 2
