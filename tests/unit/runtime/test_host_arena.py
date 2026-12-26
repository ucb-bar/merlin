"""Exercise scratch reuse on typed aliases and opaque buffer uses."""

import pytest
from xdsl.dialects import memref

from merlin.compiler.frontend import ir
from merlin.runtime.host_phase import HostProfile, place_host_temporaries


def _offsets(body, *, reuse=True):
    module = ir.parse(f"""module {{
        func.func private @external(memref<8xi32>)
        func.func @forward(%out: memref<8xi32>) {{ {body} func.return }}
    }}""", dialects=(memref.MemRef,))
    module.verify()
    size = place_host_temporaries(ir.entry_function(module), reuse=reuse)
    module.verify()
    return size, [view.byte_shift.owner.value.value.data for view in module.walk() if isinstance(view, memref.ViewOp)]


_NONOVERLAPPING = """
    %a = memref.alloc() : memref<8xi32>
    %view = memref.subview %a[0] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1]>>
    %d = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    memref.store %d, %view[%c0] : memref<4xi32, strided<[1]>>
    %b = memref.alloc() : memref<8xi32>
    memref.store %d, %b[%c0] : memref<8xi32>
"""


def test_reuse_when_entire_alias_chain_has_finished():
    assert _offsets(_NONOVERLAPPING) == (32, [0, 0])
    called = _NONOVERLAPPING.replace("%b = memref.alloc()", "func.call @external(%a) : (memref<8xi32>) -> ()\n    %b = memref.alloc()")
    assert _offsets(called) == (32, [0, 0])
    assert _offsets(_NONOVERLAPPING, reuse=False) == (96, [0, 64])


@pytest.mark.parametrize("later_use", [
    "memref.store %d, %view[%c0] : memref<4xi32, strided<[1]>>",
    '"memref.copy"(%a, %b) : (memref<8xi32>, memref<8xi32>) -> ()',
])
def test_live_view_or_shared_consumer_prohibits_reuse(later_use):
    assert _offsets(_NONOVERLAPPING + later_use) == (96, [0, 64])


@pytest.mark.parametrize("escape", [
    '%pointer = "memref.extract_aligned_pointer_as_index"(%a) : (memref<8xi32>) -> index',
    '"test.external"(%view) : (memref<4xi32, strided<[1]>>) -> ()',
    """
    %condition = arith.constant true
    scf.if %condition {
      memref.store %d, %view[%c0] : memref<4xi32, strided<[1]>>
    }
    """,
])
def test_opaque_or_nested_uses_keep_their_own_allocation(escape):
    body = _NONOVERLAPPING.replace("%b = memref.alloc()", f"{escape}\n    %b = memref.alloc()")
    assert _offsets(body) == (96, [0, 64])


def test_conditional_allocations_pin_distinct_slots():
    body = """
      %condition = arith.constant true
      scf.if %condition {
        %a = memref.alloc() : memref<8xi32>
        func.call @external(%a) : (memref<8xi32>) -> ()
      } else {
        %b = memref.alloc() : memref<8xi32>
        func.call @external(%b) : (memref<8xi32>) -> ()
      }
    """
    assert _offsets(body) == (96, [0, 64])


def test_loop_allocations_still_require_an_iteration_lifetime_proof():
    with pytest.raises(ValueError, match="static dense allocation"):
        _offsets("""
           %c0 = arith.constant 0 : index
           %c2 = arith.constant 2 : index
           %c1 = arith.constant 1 : index
           scf.for %i = %c0 to %c2 step %c1 {
             %a = memref.alloc() : memref<8xi32>
             func.call @external(%a) : (memref<8xi32>) -> ()
           }
        """)


def test_host_profile_takes_a_boolean(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    profile = runtime / "host.json"
    assert HostProfile.load(tmp_path).reuse_host_temporaries
    profile.write_text('{"reuse_host_temporaries": false}')
    assert not HostProfile.load(tmp_path).reuse_host_temporaries
    profile.write_text('{"reuse_host_temporaries": 1}')
    with pytest.raises(ValueError, match="invalid host profile options"):
        HostProfile.load(tmp_path)
