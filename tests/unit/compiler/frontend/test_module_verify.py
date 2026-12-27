"""``ir.verify`` accepts and refuses what xDSL's own module verify does, with one symbol table for all calls."""

import pytest
from xdsl import traits
from xdsl.dialects import func
from xdsl.dialects.builtin import FunctionType, StringAttr, SymbolRefAttr, UnregisteredOp, f32
from xdsl.ir import Block, ErasedSSAValue, Region
from xdsl.utils import symbol_table

from merlin.compiler.frontend import ir

CALLS = 50


def program(count=CALLS, extra=""):
    """``count`` functions, then an entry that calls each of them once."""
    functions = "\n".join(f"func.func private @f{i}(%x: f32) -> f32 {{ func.return %x : f32 }}" for i in range(count))
    calls = "\n".join(f"%v{i} = func.call @f{i}(%x) : (f32) -> f32" for i in range(count))
    return ir.parse(f"""builtin.module {{
      {functions}
      {extra}
      func.func @main(%x: f32, %n: i32) -> f32 {{
        {calls}
        func.return %x : f32
      }}
    }}""")


def entry(module):
    return next(op for op in module.ops if isinstance(op, func.FuncOp) and op.sym_name.data == "main").body.block


def last_call(module):
    return [op for op in module.walk() if isinstance(op, func.CallOp)][-1]


def missing(module):
    last_call(module).callee = SymbolRefAttr("absent")


def nested_name(module):
    last_call(module).properties["callee"] = SymbolRefAttr("inner", ["g"])


def call_in_an_unregistered_operation(module):
    call = last_call(module)
    call.detach()
    entry(module).insert_op_before(UnregisteredOp.with_name("test.region").create(
        regions=[Region(Block([call, UnregisteredOp.with_name("test.end").create()]))]), entry(module).last_op)


def operand_type(module):
    last_call(module).operands[0] = entry(module).args[1]


def operand_count(module):
    last_call(module).operands = []


def result_type(module):
    next(iter(module.ops)).function_type = FunctionType.from_lists([f32], [])
    next(op for op in module.walk() if isinstance(op, func.ReturnOp)).operands = []


def not_a_function(module):
    entry(module).insert_op_before(func.CallOp("inner", [], []), last_call(module))


def duplicate(module):
    list(module.ops)[1].sym_name = StringAttr("f0")
    list(entry(module).ops)[1].callee = SymbolRefAttr("f0")


def extra_property(module):
    last_call(module).properties["other"] = StringAttr("x")


def call_ends_the_block(module):
    block = entry(module)
    block.erase_op(block.last_op)


def a_region(module):
    last_call(module).add_region(Region())


def a_successor(module):
    last_call(module).successors = [entry(module)]


def erased_operand(module):
    last_call(module).operands[0] = ErasedSSAValue(f32, entry(module).args[0])


def bad_return(module):
    entry(module).last_op.operands = []


def empty_block(module):
    function = next(iter(module.ops))
    function.detach_region(function.body)
    function.add_region(Region(Block(arg_types=[f32])))


def wrong_parent(module):
    last_call(module).parent = next(iter(module.ops)).body.block


def argument_outside_its_region(module):
    next(op for op in module.walk() if isinstance(op, func.ReturnOp)).operands = [entry(module).args[0]]


def result_outside_its_region(module):
    next(op for op in module.walk() if isinstance(op, func.ReturnOp)).operands = [last_call(module).results[0]]


@pytest.mark.parametrize("change", [missing, nested_name, call_in_an_unregistered_operation, operand_type, operand_count, result_type, not_a_function, duplicate,
                                    extra_property, call_ends_the_block, a_region, a_successor, erased_operand,
                                    bad_return, empty_block, wrong_parent, argument_outside_its_region,
                                    result_outside_its_region])
def test_a_broken_module_is_refused_as_xdsl_refuses_it(change):
    module = program(extra="builtin.module @inner { func.func @g(%x: f32) -> f32 { func.return %x : f32 } }")
    module.verify()
    ir.verify(module)
    change(module)
    with pytest.raises(Exception) as expected:
        module.verify()
    with pytest.raises(expected.type):
        ir.verify(module)


def test_a_call_finds_only_the_symbols_of_its_nearest_module():
    module = program(extra="builtin.module @inner { func.func @g(%x: f32) -> f32 { %y = func.call @f0(%x) : (f32) -> f32\n"
                           "func.return %y : f32 } }")
    for check in (module.verify, lambda: ir.verify(module)):
        with pytest.raises(Exception, match="could not be found in symbol table"):
            check()


def test_every_call_reads_one_table_that_the_next_verify_builds_again(monkeypatch):
    module, tables = program(), []
    table = symbol_table.SymbolTable
    monkeypatch.setattr(symbol_table.SymbolTable, "__init__", lambda self, op, real=table.__init__: tables.append(op) or real(self, op))
    monkeypatch.setattr(traits.SymbolTable, "lookup_symbol", staticmethod(lambda *_: pytest.fail("a scan of the module")))
    ir.verify(module)
    assert tables == [module]
    block = entry(module)
    module.body.block.add_op(func.FuncOp.external("late", [f32], [f32]))
    block.insert_op_before(func.CallOp("late", [block.args[0]], [f32]), block.last_op)
    ir.verify(module)
    assert tables == [module, module]


def test_xdsl_still_checks_a_call_only_as_known_here():
    definition = func.CallOp.get_irdl_definition()
    assert [type(trait).__name__ for trait in definition.traits] == ["CallOpSymbolUserOpInterface"]
    assert list(definition.properties) == ["callee"] and not definition.attributes and not definition.regions
