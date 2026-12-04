"""Find duplicate pure operations from two different frontend sites."""
from xdsl.dialects import arith
from xdsl.dialects.builtin import StringAttr, i32

from merlin.compiler.normalize.cse import common_pure_operations

if __name__ == "__main__":
    operand = arith.ConstantOp.from_int_and_width(7, i32)
    first, second = (arith.AddiOp(operand, operand) for _ in range(2))
    for op, site in ((first, "query"), (second, "key")):
        op.attributes["frontend.site"] = StringAttr(site)
    assert list(common_pure_operations([first, second], location_attributes=("frontend.site",))) == [(second, first)]
