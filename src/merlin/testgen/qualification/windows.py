"""Connected conversion and non-overlapping 2-by-2 window probes."""

from xdsl.dialects import func
from xdsl.ir import Region

from merlin.compiler.frontend import ir
from merlin.compiler.interface import moves
from merlin.compiler.interface.tiles import _element
from merlin.compiler.placement import outlined


def connect(design, producer, move, shape, fmt):
    """Reinterpret a tile as channels of two scanlines. Return one patch per row."""
    rows, cols = shape
    module = ir.parse(producer)
    entry = ir.entry_function(module).body.block
    value, = entry.last_op.operands
    element = _element(fmt)
    if (cols % 4 or len(entry.args) != 1 or value.type.element_type != element
            or value.type.get_shape() != tuple(shape) or entry.args[0].type.element_type == element):
        return None
    channels = cols // 4
    tile = str(value.type)
    flat = f"tensor<{rows * cols}x{element}>"
    image = f"tensor<1x{channels}x2x{2 * rows}x{element}>"
    patches = f"tensor<1x{channels}x2x2x1x{rows}x{element}>"
    matrix = f"tensor<{cols}x{rows}x{element}>"
    helper = ir.parse(f"""
    func.func @windows(%x: {tile}) -> {tile} {{
      %line = tensor.collapse_shape %x [[0, 1]] : {tile} into {flat}
      %image = tensor.expand_shape %line [[0, 1, 2, 3]] output_shape [1, {channels}, 2, {2 * rows}] : {flat} into {image}
      %empty = tensor.empty() : {patches}
      %windows = linalg.generic {{
        indexing_maps = [affine_map<(n,c,h,w,y,x) -> (n,c,y*2+h,x*2+w)>,
                         affine_map<(n,c,h,w,y,x) -> (n,c,h,w,y,x)>],
        iterator_types = ["parallel","parallel","parallel","parallel","parallel","parallel"]
      }} ins(%image : {image}) outs(%empty : {patches}) {{
        ^bb0(%code: {element}, %unused: {element}):
          linalg.yield %code : {element}
      }} -> {patches}
      %panel = tensor.collapse_shape %windows [[0, 1, 2, 3], [4, 5]] : {patches} into {matrix}
      %out = tensor.empty() : {tile}
      %result = linalg.transpose ins(%panel : {matrix}) outs(%out : {tile}) permutation = [1, 0]
      return %result : {tile}
    }}""")
    region = ir.entry_function(helper).body
    body = region.detach_block(region.block)
    call = outlined.insert_boundary(module, [value], Region(body), design.name, move, "move",
                                    sha256=moves.recognize(body).sha256)
    entry.erase_op(entry.last_op)
    entry.add_ops((call, func.ReturnOp(*call.results)))
    outlined.verify(module, [design])
    return ir.print_generic(module)
