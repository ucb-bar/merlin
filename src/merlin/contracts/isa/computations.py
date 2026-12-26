"""The computations that an accelerator can reasonably do.

This list is the vocabulary of ``kind`` and ``steps`` in :mod:`merlin.contracts.isa.operations`. It is larger than what
the bundled designs use, so a new design finds its computations here. Nothing in it names a target, a number format or
an operator of a frontend. :mod:`merlin.contracts.numerics.computations` gives the meaning of each one in NumPy.
:mod:`merlin.testgen.support.aten` finds the PyTorch operators that compute exactly this, and
:mod:`merlin.compiler.discovery.steps` the ones that contain it as a part.

A name is a linalg named operation. Where linalg has none, it is an operation of the MLIR dialects math, arith or tosa,
or the common name in machine learning. ``SPELLINGS`` lists the MLIR operations with another name.

``operands`` gives the axes of each operand, one letter for an axis. An elementwise computation has none, since its
operands all have the same shape. After a colon comes what the operand holds, if not any numbers: ``bool``, ``positive``
numbers, one ``number``, or ``index`` and the axis it points into. ``attributes`` gives values to try for each parameter
that is not an operand, or a function from the sizes of the axes to such values. If the first value is ``None``, the
computation may go without that parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

ELEMENTWISE, REDUCTION, CONTRACTION, CONVOLUTION, POOLING, NORMALIZATION, MOVEMENT, CONVERSION = (
    "elementwise", "reduction", "contraction", "convolution", "pooling", "normalization", "movement", "conversion")


@dataclass(frozen=True)
class Computation:
    name: str
    group: str
    operands: tuple[str, ...]
    result: str = ""              # its axes, if they are needed to find it in another order
    attributes: dict = field(default_factory=dict)
    optional: int = 0             # how many of the last operands it may go without
    elements: str = "f"           # defined for floating point (f), integers (i), truth values (b)


COMPUTATIONS: dict[str, Computation] = {}


def _add(group, names, operands, result="", **more):
    for name in names.split():
        COMPUTATIONS[name] = Computation(name, group, tuple(operands), result, **more)


# Elementwise
_add(ELEMENTWISE, "negf abs sign square relu relu6", [""], elements="fi")
_add(ELEMENTWISE, "reciprocal sqrt rsqrt cbrt exp exp2 expm1 log log2 log10 log1p sin cos tan asin acos atan sinh cosh "
     "tanh asinh acosh atanh erf erfc erfinv lgamma floor ceil trunc round roundeven isnan isinf isfinite sigmoid "
     "log_sigmoid softplus softsign silu mish gelu gelu_tanh hard_sigmoid hard_swish selu", [""])
_add(ELEMENTWISE, "leaky_relu elu", [""], attributes={"slope": (0.2, 0.7)})
_add(ELEMENTWISE, "add sub mul div max min remainder remf squared_difference equal not_equal less less_equal greater "
     "greater_equal", ["", ""], elements="fi")
_add(ELEMENTWISE, "powf maxnum minnum floordiv atan2 copysign hypot logaddexp prelu", ["", ""])
_add(ELEMENTWISE, "ceildiv shli shrsi shrui", ["", ""], elements="i")
_add(ELEMENTWISE, "ctlz cttz ctpop", [""], elements="i")
_add(ELEMENTWISE, "andi ori xori", ["", ""], elements="ib")
_add(ELEMENTWISE, "bitwise_not", [""], elements="ib")
_add(ELEMENTWISE, "logical_and logical_or logical_xor", ["", ""], elements="b")
_add(ELEMENTWISE, "logical_not", [""], elements="b")
_add(ELEMENTWISE, "fma clamp", ["", "", ""], elements="fi")
_add(ELEMENTWISE, "lerp", ["", "", ""])
_add(ELEMENTWISE, "select", [":bool", "", ""], elements="fi")

# Reductions. Without axes they reduce everything.
AXES, AXIS = {"axes": (None, [1], [0], [0, 2], [1, 2])}, {"axis": (1, 0, 2)}
_add(REDUCTION, "reduce_sum reduce_max reduce_min reduce_prod", ["ijk"], attributes=AXES, elements="fi")
_add(REDUCTION, "reduce_and reduce_or", ["ijk"], attributes=AXES, elements="b")
_add(REDUCTION, "reduce_mean reduce_l1 reduce_l2 reduce_variance reduce_std reduce_logsumexp", ["ijk"], attributes=AXES)
_add(REDUCTION, "argmax argmin", ["ijk"], attributes={"axis": (None, 1, 0, 2)}, elements="fi")
_add(REDUCTION, "cumulative_sum cumulative_prod cumulative_max cumulative_min", ["ijk"], "ijk", attributes=AXIS, elements="fi")

# Contractions and convolutions. The last operand is what they add to.
for _name, *_axes in (("matmul", "mk", "kn", "mn"), ("batch_matmul", "bmk", "bkn", "bmn"), ("matvec", "mk", "k", "m"),
                      ("vecmat", "k", "kn", "n"), ("dot", "k", "k", ""), ("outer", "m", "n", "mn")):
    _add(CONTRACTION, _name, _axes, _axes[-1], optional=1, elements="fi")
for _x, _w, _strides, _dilations, _window in (
        ("nWc", "w", ([2], [1]), ([1], [2]), ([2], [3])),
        ("nHWc", "hw", ([2, 1], [1, 2]), ([1, 2], [2, 1]), ([2, 3], [3, 2])),
        ("nDHWc", "dhw", ([2, 1, 1], [1, 2, 1]), ([1, 1, 2], [1, 2, 1]), ([2, 2, 1], [1, 2, 2]))):
    _name, _steps = f"{len(_w)}d_{_x.lower()}_{_w}", {"strides": (None, *_strides), "dilations": (None, *_dilations)}
    _add(CONVOLUTION, f"conv_{_name}cf transposed_conv_{_name}cf", [_x, f"{_w}cf", "f"], f"{_x[:-1]}f", optional=1,
         attributes=_steps, elements="fi")
    _add(CONVOLUTION, f"depthwise_conv_{_name}c", [_x, f"{_w}c", "c"], _x, optional=1, attributes=_steps, elements="fi")
    _add(POOLING, " ".join(f"pooling_{_x.lower()}_{kind}" for kind in ("max", "min", "sum")), [_x], _x,
         attributes={"window": _window, **_steps}, elements="fi")
    _add(POOLING, f"pooling_{_x.lower()}_mean", [_x], _x, attributes={"window": _window, **_steps})

# Normalisation and attention
EPSILON = {"epsilon": (0.01, 0.3)}
_add(NORMALIZATION, "softmax log_softmax", ["ijk"], "ijk", attributes=AXIS)
_add(NORMALIZATION, "layer_norm", ["nmc", "c", "c"], "nmc", optional=2, attributes=EPSILON)
_add(NORMALIZATION, "rms_norm", ["nmc", "c"], "nmc", optional=1, attributes=EPSILON)
_add(NORMALIZATION, "batch_norm", ["nHWc", "c", "c:positive", "c", "c"], "nHWc", optional=2, attributes=EPSILON)
_add(NORMALIZATION, "group_norm", ["nHWc", "c", "c"], "nHWc", optional=2, attributes={"groups": (2, 1), **EPSILON})
_add(NORMALIZATION, "attention", ["bmk", "bpk", "bpn"], "bmn")


# Movement: the values do not change
def _move(name, operands, result="", elements="fib", **attributes):
    _add(MOVEMENT, name, operands, result, attributes=attributes, elements=elements)


_move("copy", [""])
_move("transpose", ["ijk"], axes=([2, 0, 1], [1, 0, 2], [0, 2, 1]))
_move("broadcast", ["j"], "ij", shape=lambda size: ([size["i"], size["j"]],))
_move("fill", [":number"], shape=([3, 4], [2, 5, 3]), elements="fi")
_move("reshape", ["ijk"], shape=lambda size: ([size["i"], size["j"] * size["k"]], [size["i"] * size["j"], size["k"]]))
_move("expand_dims", ["ij"], axis=(1, 0, 2))
_move("concat", ["ijk", "ijk"], **AXIS)
_move("slice", ["ijk"], axis=(1, 0, 2), start=(None, 1, 0), stop=(None, 4, 3), step=(None, 2, 1))
_move("insert_slice", ["ijk", "idk"], "ijk", axis=(1,), start=(1, 0), stop=(3, 2))
_move("extract", ["ijk"], axis=(1, 0, 2), index=(1, 2))
_move("diagonal", ["ij"], offset=(1, 0, -1))
_move("pad", ["ij"], amounts=([1, 2], [3, 0]), value=(None, 1.5, -2.0), elements="f")
_move("pad_reflect pad_edge", ["ij"], amounts=([1, 2], [2, 0]), elements="fi")
_move("reverse", ["ijk"], axis=([1], [0, 2]))
_move("roll", ["ijk"], shift=(1, 2), axis=(1, 0))
_move("tile", ["ij"], reps=([2, 3], [3, 1]))
_move("repeat", ["ijk"], repeats=(2, 3), axis=(1, 0))
_move("take", ["ijk", "n:index i"], **AXIS)
_move("embedding", ["ij", "nm:index i"])
_move("gather", ["ijk", "ijk:index"], "ijk", **AXIS)
_move("scatter", ["ijk", "ijk:index", "ijk"], "ijk", **AXIS)
_move("scatter_add scatter_prod scatter_max scatter_min", ["ijk", "ijk:index", "ijk"], "ijk", elements="fi", **AXIS)
_move("index_copy", ["ijk", "n:index i", "njk"], "ijk")
_move("index_add", ["ijk", "n:index i", "njk"], "ijk", elements="fi")
_move("masked_select", ["", ":bool"])
_move("masked_scatter", ["", ":bool", ""])
_move("tril triu", ["ij"], k=(1, -1, 0))
_move("sort", ["ijk"], "ijk", elements="fi", **AXIS)
_move("argsort", ["ijk"], "ijk", elements="f", **AXIS)
_move("top_k", ["ijk"], k=(2, 3), elements="fi", **AXIS)
_move("iota", [], start=(1, 0), stop=(9, 12), step=(2, 3), elements="i")
_move("resize_nearest_2d resize_bilinear_2d", ["nHWc"], "nHWc", factors=([2.0, 3.0], [3.0, 1.0]), elements="f")

# Conversions. quantize divides by the scale and rounds to the format of the result, dequantize multiplies. bitcast
# keeps the bits and reads them as another type.
_add(CONVERSION, "cast", [""], attributes={"dtype": ("float32", "int32", "int64")}, elements="fi")
_add(CONVERSION, "bitcast", [""], attributes={"dtype": ("int64",)})
_add(CONVERSION, "quantize dequantize", ["ij", "i"], "ij", optional=1)

# What gives a truth value.
TRUTH = frozenset("equal not_equal less less_equal greater greater_equal isnan isinf isfinite logical_and logical_or logical_xor "
                  "logical_not reduce_and reduce_or".split())

# What multiplies activations with weights.
CONTRACTIONS = {name for name, row in COMPUTATIONS.items() if row.group in (CONTRACTION, CONVOLUTION)}

# The MLIR operations of the dialects arith, math, linalg, tosa and tensor that do the same under another name. Signed and
# unsigned integers, zero points and the order of the axes are properties of the formats and operands, not another
# computation. arith.cmpf and arith.cmpi are missing, since their predicate decides which comparison they are.
SPELLINGS = {name: tuple(spelled.split()) for name, spelled in {
    "negf": "tosa.negate",
    "abs": "math.absf math.absi",
    "add": "arith.addf arith.addi",
    "sub": "arith.subf arith.subi",
    "mul": "arith.mulf arith.muli",
    "div": "arith.divf arith.divsi arith.divui linalg.div_unsigned tosa.intdiv",
    "max": "arith.maximumf arith.maxsi arith.maxui tosa.maximum",
    "min": "arith.minimumf arith.minsi arith.minui tosa.minimum",
    "maxnum": "arith.maxnumf arith.maximumnumf",
    "minnum": "arith.minnumf arith.minimumnumf",
    "remf": "arith.remsi arith.remui",
    "floordiv": "arith.floordivsi",
    "ceildiv": "arith.ceildivsi arith.ceildivui",
    "powf": "math.fpowi math.ipowi tosa.pow",
    "clamp": "math.clampf",
    "shli": "tosa.logical_left_shift",
    "shrsi": "tosa.arithmetic_right_shift",
    "shrui": "tosa.logical_right_shift",
    "ctlz": "tosa.clz",
    "andi": "tosa.bitwise_and",
    "ori": "tosa.bitwise_or",
    "xori": "tosa.bitwise_xor",
    "reduce_prod": "tosa.reduce_product",
    "reduce_and": "tosa.reduce_all",
    "reduce_or": "tosa.reduce_any",
    "matmul": "linalg.quantized_matmul linalg.mmt4d linalg.batch_reduce_matmul",
    "batch_matmul": "linalg.quantized_batch_matmul linalg.batch_mmt4d linalg.batch_matvec linalg.batch_vecmat "
                    "tosa.matmul tosa.matmul_t tosa.matmul_t_block_scaled",
    "conv_1d_nwc_wcf": "linalg.conv_1d linalg.conv_1d_ncw_fcw",
    "conv_2d_nhwc_hwcf": "linalg.conv_2d linalg.conv_2d_nhwc_hwcf_q linalg.conv_2d_nhwc_fhwc "
                         "linalg.conv_2d_nhwc_fhwc_q linalg.conv_2d_nchw_fchw linalg.conv_2d_nchw_fchw_q "
                         "linalg.conv_2d_ngchw_fgchw linalg.conv_2d_ngchw_gfchw linalg.conv_2d_ngchw_gfchw_q "
                         "linalg.conv_2d_nhwgc_gfhwc linalg.conv_2d_nhwgc_gfhwc_q tosa.conv2d tosa.conv2d_block_scaled",
    "conv_3d_ndhwc_dhwcf": "linalg.conv_3d linalg.conv_3d_ndhwc_dhwcf_q linalg.conv_3d_ncdhw_fcdhw tosa.conv3d",
    "transposed_conv_2d_nhwc_hwcf": "tosa.transpose_conv2d",
    "depthwise_conv_1d_nwc_wc": "linalg.depthwise_conv_1d_ncw_cw linalg.depthwise_conv_1d_nwc_wcm",
    "depthwise_conv_2d_nhwc_hwc": "linalg.depthwise_conv_2d_nchw_chw linalg.depthwise_conv_2d_nhwc_hwc_q "
                                  "linalg.depthwise_conv_2d_nhwc_hwcm linalg.depthwise_conv_2d_nhwc_hwcm_q "
                                  "tosa.depthwise_conv2d",
    "depthwise_conv_3d_ndhwc_dhwc": "linalg.depthwise_conv_3d_ncdhw_cdhw linalg.depthwise_conv_3d_ndhwc_dhwcm",
    "pooling_nwc_max": "linalg.pooling_ncw_max linalg.pooling_nwc_max_unsigned",
    "pooling_nwc_min": "linalg.pooling_nwc_min_unsigned",
    "pooling_nwc_sum": "linalg.pooling_ncw_sum",
    "pooling_nhwc_max": "linalg.pooling_nchw_max linalg.pooling_nhwc_max_unsigned tosa.max_pool2d "
                        "tosa.max_pool2d_adaptive",
    "pooling_nhwc_min": "linalg.pooling_nhwc_min_unsigned",
    "pooling_nhwc_sum": "linalg.pooling_nchw_sum",
    "pooling_nhwc_mean": "tosa.avg_pool2d tosa.avg_pool2d_adaptive",
    "copy": "tosa.identity",
    "fill": "tensor.splat",
    "reshape": "tensor.expand_shape tensor.collapse_shape tosa.reshape_block_scaled",
    "slice": "tensor.extract_slice",
    "take": "tosa.gather tosa.row_gather tosa.row_gather_block_scaled tosa.table",
    "iota": "linalg.index",
    "resize_nearest_2d": "tosa.resize",      # and resize_bilinear_2d, by its mode
    "cast": "arith.extf arith.truncf arith.extsi arith.extui arith.trunci arith.sitofp arith.uitofp arith.fptosi "
            "arith.fptoui arith.convertf arith.index_cast arith.index_castui",
    "quantize": "arith.scaling_truncf tosa.cast_to_block_scaled tosa.rescale",
    "dequantize": "arith.scaling_extf tosa.cast_from_block_scaled",
}.items()}
_SPELLED = {spelled: name for name, row in SPELLINGS.items() for spelled in row}


def computation_of(operation):
    """The computation that an MLIR operation does, such as ``add`` for ``arith.addf``, or None."""
    name = operation.partition(".")[2]
    return _SPELLED.get(operation, name if name in COMPUTATIONS else None)
