"""ScopedParser reads and refuses what xDSL's own parser does, and copies no table of names."""

import pytest
from xdsl.parser import Parser
from xdsl.utils.exceptions import ParseError

from merlin.common.dense_float_parser import ScopedParser
from merlin.compiler.frontend import ir

NESTED = """builtin.module {
  func.func @f(%a: f32, %b: f32, %c: i1) -> f32 {
    "test.later"(%late) : (f32) -> ()
    %late = arith.addf %a, %b : f32
    %x = scf.if %c -> (f32) {
      %y = arith.mulf %late, %a : f32
      scf.yield %y : f32
    } else {
      %y = arith.mulf %late, %b : f32
      scf.yield %y : f32
    }
    %y = "test.blocks"(%x) ({
    ^first(%p: f32, %q: i32):
      "test.jump"(%p, %q)[^second] : (f32, i32) -> ()
    ^second(%r: f32, %s: f32):
      "test.end"(%r, %late) : (f32, f32) -> ()
    }) : (f32) -> f32
    func.return %y : f32
  }
  func.func @g(%a: f32) -> f32 {
    func.return %a : f32
  }
}"""


def test_reads_the_same_program():
    module = ScopedParser(ir.context(), NESTED).parse_module()
    module.verify()
    assert ir.print_generic(module) == ir.print_generic(Parser(ir.context(), NESTED).parse_module())


@pytest.mark.parametrize("text", [
    pytest.param('"t.a"() ({\n  %b = "t.b"() : () -> i32\n}) : () -> ()\n"t.c"(%b) : (i32) -> ()', id="after-its-region"),
    pytest.param('"t.a"() ({\n^bb0(%b: i32):\n  "t.b"() : () -> ()\n}, {\n  "t.c"(%b) : (i32) -> ()\n}) : () -> ()',
                 id="in-the-next-region"),
    pytest.param('%a = "t.a"() : () -> i32\n"t.b"() ({\n^bb0(%a: i32):\n  "t.c"() : () -> ()\n}) : () -> ()', id="defined-outside"),
    pytest.param('%a = "t.a"() ({\n  %a = "t.b"() : () -> i32\n  %a = "t.c"() : () -> i32\n}) : () -> i32', id="defined-twice"),
])
def test_refuses_the_same_programs(text):
    errors = []
    for parser in (Parser, ScopedParser):
        with pytest.raises(ParseError) as error:
            parser(ir.context(), text).parse_module()
        errors.append(str(error.value))
    assert errors[0] == errors[1]


def test_all_regions_share_one_table_of_names():
    tables = []

    class Watched(ScopedParser):
        def parse_optional_operation(self):
            tables.append(self.ssa_values)
            return super().parse_optional_operation()

    Watched(ir.context(), NESTED).parse_module()
    assert len(tables) > 10 and all(table is tables[0] for table in tables)
