"""Ownership of a host-driven tensor recurrence with an exact device product."""

from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import bufferization, memref

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.schedule import program
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import requirements, verify_program
from merlin.runtime.host_recurrence import lower_tensor_recurrences
from merlin.verification.reference import evaluate

GEMMINI = load_design(Path(__file__).resolve().parents[4] / "examples/designs/gemmini/spec")
PLAN = {"schema": "merlin.plan", "placement": {"tensor_loops": True}}
LOOP = """module {
  func.func @forward(%rhs: tensor<16x16xi8>, %initial: tensor<16x16xi32>, %trip: tensor<1xi32>)
      -> (tensor<16x16xi32>, tensor<16x16xi32>, tensor<1xi32>) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %z = arith.constant 0 : i32
    %inc = arith.constant 1 : i32
    %limit_i32 = tensor.extract %trip[%zero] : tensor<1xi32>
    %limit = arith.index_cast %limit_i32 : i32 to index
    %seen, %final_state = scf.for %iv = %zero to %limit step %one iter_args(%calls = %z, %carry = %initial)
        -> (i32, tensor<16x16xi32>) {
      %parity = arith.remui %iv, %two : index
      %execute = arith.cmpi eq, %parity, %zero : index
      %next_calls, %next_state = scf.if %execute -> (i32, tensor<16x16xi32>) {
        %staging = tensor.empty() : tensor<16x16xi8>
        %input = linalg.generic {indexing_maps = [affine_map<(i,j)->(i,j)>,affine_map<(i,j)->(i,j)>],
             iterator_types = ["parallel","parallel"]}
            ins(%carry : tensor<16x16xi32>) outs(%staging : tensor<16x16xi8>) {
          ^bb0(%v: i32, %dst: i8):
            %iv32 = arith.index_cast %iv : index to i32
            %n = arith.addi %v, %iv32 : i32
            %q = arith.trunci %n : i32 to i8
            linalg.yield %q : i8
        } -> tensor<16x16xi8>
        %empty = tensor.empty() : tensor<16x16xi32>
        %init = linalg.fill ins(%z : i32) outs(%empty : tensor<16x16xi32>) -> tensor<16x16xi32>
        %dot = linalg.generic {
            indexing_maps = [affine_map<(m,n,k) -> (m,k)>, affine_map<(m,n,k) -> (k,n)>,
                             affine_map<(m,n,k) -> (m,n)>], iterator_types = ["parallel", "parallel", "reduction"]
          } ins(%input, %rhs : tensor<16x16xi8>, tensor<16x16xi8>) outs(%init : tensor<16x16xi32>) {
        ^bb0(%a: i8, %b: i8, %c: i32):
          %aa = arith.extsi %a : i8 to i32
          %bb = arith.extsi %b : i8 to i32
          %p = arith.muli %aa, %bb : i32
          %s = arith.addi %p, %c : i32
          linalg.yield %s : i32
        } -> tensor<16x16xi32>
        %updated = arith.addi %calls, %inc : i32
        scf.yield %updated, %dot : i32, tensor<16x16xi32>
      } else {
        scf.yield %calls, %carry : i32, tensor<16x16xi32>
      }
      scf.yield %next_calls, %next_state : i32, tensor<16x16xi32>
    }
    %count = tensor.from_elements %seen : tensor<1xi32>
    return %final_state, %initial, %count : tensor<16x16xi32>, tensor<16x16xi32>, tensor<1xi32>
  }
}"""


def direct_loop(text):
    """Use the same tensor and scalar updates in every iteration."""
    start, _, tail = text.partition("      %parity =")
    _, _, tail = tail.partition("        %staging =")
    body, _, tail = tail.partition("        scf.yield %updated, %dot")
    _, _, end = tail.partition("      scf.yield %next_calls, %next_state : i32, tensor<16x16xi32>")
    return start + "        %staging =" + body + "      scf.yield %updated, %dot : i32, tensor<16x16xi32>" + end


def inputs():
    rng = np.random.default_rng(552)
    rhs = rng.integers(-3, 4, (16, 16), dtype=np.int8)
    seed = rng.integers(-18, 19, (16, 16), dtype=np.int32)
    return rhs, seed


def expected(rhs, seed, count, *, direct=False):
    carry = seed.copy()
    iterations = range(0, count, 1 if direct else 2)
    for iv in iterations:
        carry = (carry + iv).astype(np.int8).astype(np.int32) @ rhs.astype(np.int32)
    return carry, seed, np.array([len(iterations)], dtype=np.int32)


def compile_source(text=LOOP, plan=PLAN):
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    return lower_prepared(prepared, [GEMMINI], plan)


def test_tensor_recurrence_has_an_owned_native_destination():
    lowered = compile_source()
    assert lowered.placement["dispatches"] == 1
    placed = PlacedProgram(lowered.text, GEMMINI)
    assert placed.contracts()[0]["command_proof"]
    step, = (row for row in placed.schedule.record()["steps"] if "loop" in row)
    assert step["owned_carry"] == 1
    assert len(step["loop"]["returns"]) == 2
    assert program.read(placed.schedule.text, placed.module).sha256 == placed.schedule.sha256
    contracts = {}
    requirements(lowered.text, contracts=contracts)
    assert contracts[0]["owned_carry"] == step["owned_carry"]
    for count in (0, 1, 4, 5):
        rhs, seed = inputs()
        args = [rhs, seed, np.array([count], dtype=np.int32)]
        observed = []
        result = evaluate(placed.module, args, observe_placed=observed.append)
        assert len(observed) == (count + 1) // 2
        for actual, target in zip(result, expected(rhs, seed, count), strict=True):
            np.testing.assert_array_equal(actual, target)

    placed.bind(0, "native_dot")
    host, _ = placed.host_graph()
    bindings = {"0": "native_dot"}
    assert verify_program(lowered.text, host, bindings, device_symbols={"native_dot"})["bindings"] == [
        {"index": 0, "symbol": "native_dot"},
    ]
    module = ir.parse(host, dialects=(bufferization.Bufferization, memref.MemRef))
    call = next(op for op in module.walk() if op.name == "func.call")
    copy = next(op for op in module.walk() if isinstance(op, bufferization.MaterializeInDestinationOp))
    call.operands = (*call.operands[:2], copy.dest)
    with pytest.raises(ValueError, match="SSA ports"):
        verify_program(lowered.text, ir.print_generic(module), bindings, device_symbols={"native_dot"})


@pytest.mark.parametrize(("old", "new"), [
    ("scf.yield %calls, %carry", "scf.yield %calls, %initial"),
    ("scf.yield %updated, %dot", "scf.yield %updated, %carry"),
    ("scf.yield %next_calls, %next_state", "scf.yield %next_calls, %initial"),
    ("outs(%staging : tensor<16x16xi8>)", "outs(%rhs : tensor<16x16xi8>)"),
    ("%updated = arith.addi %calls, %inc",
     "%old = tensor.extract %carry[%zero, %zero] : tensor<16x16xi32>\n"
     "        %updated = arith.addi %calls, %old"),
])
def test_tensor_recurrence_refuses_escaping_or_aliased_destinations(old, new):
    assert compile_source(LOOP.replace(old, new)).placement["dispatches"] == 0


def test_tensor_recurrence_is_separate_from_scalar_opt_in():
    assert compile_source(plan={"schema": "merlin.plan", "placement": {"loops": True}}).placement["dispatches"] == 0


@pytest.mark.parametrize("source", [LOOP, direct_loop(LOOP)], ids=["conditional", "direct"])
def test_host_recurrence_preserves_the_contraction_without_an_accelerator_call(source):
    module = ir.parse(source)
    entry = ir.entry_function(module)
    original = entry.function_type
    original_dot = next(op for op in module.walk() if ir.integer_contraction(op)).body.block
    assert lower_tensor_recurrences(module, entry_symbol="forward") == 1
    module.verify()
    assert lower_tensor_recurrences(module, entry_symbol="forward") == 0
    assert entry.function_type == original
    assert not any(op.name == "func.call" for op in module.walk())
    generic = [op for op in module.walk() if op.name == "linalg.generic"]
    assert ir.same_typed_graph(generic[-1].body.block, original_dot)
    copies = [op for op in module.walk() if isinstance(op, bufferization.MaterializeInDestinationOp)]
    copy, = copies
    assert generic[-1].is_before_in_block(copy)

    unsafe = ir.parse(source.replace("ins(%carry : tensor<16x16xi32>)", "ins(%initial : tensor<16x16xi32>)"))
    source = ir.print_generic(unsafe)
    assert lower_tensor_recurrences(unsafe, entry_symbol="forward") == 0
    assert ir.print_generic(unsafe) == source
