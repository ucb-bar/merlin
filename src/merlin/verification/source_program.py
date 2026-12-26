"""Run a source program (linalg on tensors) on names, element by element: the meaning that a compiler must keep.

Every element is a term (:mod:`.terms`) or a known number. An integer is the signed number that its bits stand for, so a
true ``i1`` is -1, and a float is the integer with its bits. Operations follow the MLIR documentation. Where MLIR leaves the result open, such as
the bits of a NaN or a conversion that does not fit, this takes what RISC-V gives.
"""

import numpy as np

from merlin.common.placed_ir import PLACEMENT
from merlin.verification.command_stream import Abstained
from merlin.verification.terms import Term, binary32, signed

SPLIT = {"arith.mulf": "mul", "arith.addf": "add", "arith.subf": "sub", "arith.divf": "div", "arith.maxnumf": "max", "arith.minnumf": "min",
         "math.sqrt": "sqrt"}
COMPARE = {"eq": ("eq", 0), "lt": ("lt", 0), "le": ("le", 0), "gt": ("lt", 1), "ge": ("le", 1)}


def element(type_):
    return str(getattr(type_, "element_type", type_))


def bits(name):
    if name == "index":
        return 64
    if name[0] not in "if" or name[0] == "f" and name != "f32":
        raise Abstained(f"no rule for numbers of type {name}")
    return int(name[1:])


def numbers(op, name):
    found = op.properties.get(name) or op.attributes.get(name)
    values = found.get_values() if hasattr(found, "get_values") else found.data
    return [v if isinstance(v, int) else int(getattr(getattr(v, "value", v), "data", getattr(v, "value", v))) for v in values]


class Source:
    cell = object  # what a tensor is an array of

    def __init__(self, module, graph, function="forward"):
        self.graph = graph
        self.defined = {}  # conversion to an integer -> whether the number fits. MLIR leaves the result open otherwise
        self.functions = {}
        for op in module.ops:
            if op.name == "func.func":
                name = op.sym_name.data
                if name in self.functions:
                    raise Abstained(f"ambiguous source function {name}")
                self.functions[name] = op
        self.function = self.functions.get(function)
        self.in_dispatch = False
        if self.function is None:
            raise Abstained(f"the source has no function {function}")

    def run(self):
        """([(element type, shape)] of the arguments, the function's results). Element i of argument n is input (n, i)."""
        block, env, arguments = self.function.body.blocks[0], {}, []
        for n, arg in enumerate(block.args):
            kind, shape = element(arg.type), tuple(arg.type.get_shape())
            self.keep(env, [arg], [self.argument(n, kind, shape)])
            arguments.append((kind, shape))
        return arguments, self.block(block, env)

    def keep(self, env, values, found):
        """Every tensor is an array, also one of a single number: in :mod:`.rows`, its name could be taken for the number."""
        env.update((v, np.asarray(x, self.cell) if hasattr(v.type, "get_shape") else x) for v, x in zip(values, found, strict=True))

    def argument(self, n, kind, shape):
        values = self.array(shape)
        for i, at in enumerate(np.ndindex(*shape)):
            values[at] = self.graph.input(bits(kind), (n, i, "float" if kind[0] == "f" else "integer"))
        return values

    def array(self, shape, value=None):
        """A tensor with the same value everywhere."""
        out = np.empty(tuple(shape), object)
        out.fill(value)
        return out

    def each(self, step, op, given, env):
        """An operation on numbers, done to tensors element by element."""
        each = np.broadcast(*(np.asarray(v, object) for v in given))
        found = self.array(each.shape)
        found.reshape(-1)[:] = [step(op, list(v), env)[0] for v in each]
        return found

    def block(self, block, env):
        for op in block.ops:
            if op.name in ("func.return", "linalg.yield", "tensor.yield"):
                return [env[o] for o in op.operands]
            step = getattr(self, op.name.replace(".", "_"), None) or getattr(self, op.name.partition(".")[0], None)
            if step is None:
                raise Abstained(f"no rule for the source operation {op.name}")
            given = [env[o] for o in op.operands]
            if op.name.startswith(("arith.", "math.")) and any(isinstance(v, np.ndarray) for v in given):
                self.keep(env, op.results, [self.each(step, op, given, env)])
            else:
                self.keep(env, op.results, step(op, given, env))
        return []

    def func_call(self, op, x, env):
        """Evaluate a placed region with fresh block bindings, as in reference.evaluate."""
        name = op.callee.root_reference.data
        target = self.functions.get(name)
        if (self.in_dispatch or op.callee.nested_references or target is None
                or PLACEMENT not in target.attributes or len(target.body.blocks) != 1):
            raise Abstained(f"unsupported source call to {name}")
        body = target.body.block
        end = body.last_op
        if (end is None or end.name != "func.return"
                or tuple(arg.type for arg in body.args) != tuple(op.operand_types)
                or tuple(end.operand_types) != tuple(op.result_types)):
            raise Abstained(f"invalid dispatch signature for {name}")
        self.in_dispatch = True
        try:
            return self.block(body, dict(zip(body.args, x, strict=True)))
        finally:
            self.in_dispatch = False

    # ---- tensors ----

    def tensor_empty(self, op, x, env): return [self.array(op.results[0].type.get_shape(), self.graph.unknown("an empty tensor"))]
    def tensor_splat(self, op, x, env): return [self.array(op.results[0].type.get_shape(), x[0])]
    def linalg_fill(self, op, x, env):
        if element(op.operands[0].type) != element(op.results[0].type):
            raise Abstained("fills with a number of another type")
        return [self.array(op.results[0].type.get_shape(), x[0])]

    def tensor_collapse_shape(self, op, x, env): return [x[0].reshape(tuple(op.results[0].type.get_shape()))]
    tensor_expand_shape = tensor_collapse_shape
    def linalg_transpose(self, op, x, env): return [np.transpose(x[0], numbers(op, "permutation"))]
    def tensor_concat(self, op, x, env): return [np.concatenate(x, axis=int(op.properties["dim"].value.data))]
    def tensor_cast(self, op, x, env): return x

    def tensor_pad(self, op, x, env):
        inside = op.regions[0].blocks[0]
        if any(o.owner is inside for i in inside.ops for o in i.operands):
            raise Abstained("pads with a value that depends on the position")
        (fill,), low = self.block(inside, env), numbers(op, "static_low")
        if min(*low, *numbers(op, "static_high"), 0) < 0:
            raise Abstained("pads by an amount that is not known")
        out = self.array(op.results[0].type.get_shape(), fill)
        out[tuple(slice(a, a + n) for a, n in zip(low, x[0].shape))] = x[0]
        return [out]

    def part(self, op):
        offsets, sizes, strides = (numbers(op, "static_" + name) for name in ("offsets", "sizes", "strides"))
        if min(*offsets, *sizes, *strides, 0) < 0:
            raise Abstained(f"{op.name} at a position that is not known")
        return *(slice(a, a + n * s, s) for a, n, s in zip(offsets, sizes, strides)), ...

    def tensor_extract_slice(self, op, x, env): return [x[0][self.part(op)].reshape(tuple(op.results[0].type.get_shape()))]

    def tensor_insert_slice(self, op, x, env):
        out, part = x[1].copy(), self.part(op)
        out[part] = x[0].reshape(out[part].shape)
        return [out]

    def linalg_generic(self, op, x, env):
        maps, body = [m.data for m in op.properties["indexing_maps"].data], op.regions[0].blocks[0]
        space = {r.position: n for m, v in zip(maps, x) for r, n in zip(m.results, np.shape(v)) if hasattr(r, "position")}
        count = len(x) - len(op.results)
        outs = [v.copy() for v in x[count:]]
        for at in np.ndindex(*(space[i] for i in range(maps[0].num_dims))):
            where, local = [tuple(m.eval(list(at), [])) for m in maps], dict(env)
            local.update(zip(body.args, (v[i] if isinstance(v, np.ndarray) else v for v, i in zip([*x[:count], *outs], where))))
            local["position"] = at
            for out, i, value in zip(outs, where[count:], self.block(body, local)):
                out[i] = value
        return outs

    def linalg_index(self, op, x, env): return [env["position"][int(op.properties["dim"].value.data)]]

    def linalg_conv_2d_nchw_fchw(self, op, x, env):
        (images, weights, out), g = (x[0], x[1], x[2].copy()), self.graph
        (sh, sw), (dh, dw), wide = numbers(op, "strides"), numbers(op, "dilations"), bits(element(op.results[0].type))
        if element(op.results[0].type)[0] != "i":
            raise Abstained("a convolution of floats adds in an order that MLIR leaves open")
        for b, f, h, w in np.ndindex(*out.shape):
            total = out[b, f, h, w]
            for c, kh, kw in np.ndindex(*weights.shape[1:]):
                total = g.add(total, g.mul(images[b, c, h * sh + kh * dh, w * sw + kw * dw], weights[f, c, kh, kw]))
            out[b, f, h, w] = g.wrap(wide, total)
        return [out]

    # ---- one element ----

    def arith_constant(self, op, x, env):
        value, kind = op.properties["value"], op.results[0].type
        data = list(value.get_values()) if hasattr(value, "get_values") else [value.value.data]
        if any(v != v and binary32(v) & 0x3FFFFF for v in data):
            raise Abstained("a constant that is not a number, with bits of its own")  # reading it may have changed them
        data = [binary32(v) if element(kind)[0] == "f" else signed(int(v), bits(element(kind))) for v in data]
        if not hasattr(kind, "get_shape"):
            return data
        out = self.array(kind.get_shape(), data[0])
        if len(data) > 1:
            out.reshape(-1)[:] = [self.array((), value)[()] for value in data]
        return [out]

    def arith(self, op, x, env):
        g, name, size = self.graph, op.name, bits(element(op.results[0].type))
        if name in SPLIT:
            return [g.call(SPLIT[name], *x)]
        whole = {"addi": g.add, "subi": g.sub, "muli": g.mul, "maxsi": g.max, "minsi": g.min, "andi": g.and_, "ori": g.or_, "xori": g.xor}
        if name[6:] in whole:
            return [g.wrap(size, whole[name[6:]](*x))]
        if name in ("arith.extsi", "arith.trunci", "arith.index_cast"):
            return [g.wrap(size, x[0])]
        if name == "arith.extui":
            narrow = bits(element(op.operands[0].type))
            return [g.ite(x[0], 1, 0) if narrow == 1 else g.low(narrow, x[0])]
        if name == "arith.sitofp":
            return [g.call("from", x[0])]
        if name == "arith.fptosi":
            found, half = g.call("to.i64.rtz" if size > 32 else "to.i32.rtz", x[0]), 2.0 ** (size - 1)
            if isinstance(found, Term):
                fits = g.mul(g.test("le", binary32(-half), x[0]), g.test("lt", x[0], binary32(half)))
                self.defined[found.at] = g.mul(self.defined.get(found.at, 1), fits)
            return [g.wrap(size, found)]
        if name == "arith.negf":
            return [g.wrap(32, g.add(x[0], 1 << 31))]
        if name in ("arith.maximumf", "arith.minimumf"):  # a NaN on either side gives a NaN
            a, b = x
            return [g.call(name[6:9], g.ite(g.test("eq", a, a), b, a), g.ite(g.test("eq", b, b), a, b))]
        if name == "arith.select":
            return [g.ite(*x)]
        raise Abstained(f"no rule for the source operation {name}")

    def arith_cmpf(self, op, x, env): return [self.graph.mul(-1, t) for t in self.compared_floats(op, x)]
    def arith_cmpi(self, op, x, env): return [self.graph.mul(-1, t) for t in self.compared_integers(op, x)]

    def compared_floats(self, op, x):
        g, (a, b) = self.graph, x
        name = ("false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une", "uno", "true")[
            op.properties["predicate"].value.data]
        ordered = g.mul(g.test("eq", a, a), g.test("eq", b, b)) if a is not b else g.test("eq", a, a)
        if name in ("false", "true"):
            return [int(name == "true")]
        if name in ("ord", "uno"):
            return [ordered if name == "ord" else g.sub(1, ordered)]
        if name == "one":
            return [g.add(g.test("lt", a, b), g.test("lt", b, a))]
        if name == "ueq":
            return [g.sub(1, g.add(g.test("lt", a, b), g.test("lt", b, a)))]
        if name[0] == "u":  # true for a NaN: the opposite of the opposite test
            opposite, swap = COMPARE[{"gt": "le", "ge": "lt", "lt": "ge", "le": "gt", "ne": "eq"}[name[1:]]]
            return [g.sub(1, g.test(opposite, *((b, a) if swap else (a, b))))]
        test, swap = COMPARE[name[1:]]
        return [g.test(test, *((b, a) if swap else (a, b)))]

    def compared_integers(self, op, x):
        g, (a, b), size = self.graph, x, bits(element(op.operands[0].type))
        name = ("eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge")[op.properties["predicate"].value.data]
        if name in ("eq", "ne"):
            return [g.eq(a, b) if name == "eq" else g.sub(1, g.eq(a, b))]
        if name[0] == "u":
            a, b = g.low(size, a), g.low(size, b)
        a, b = (a, b) if name[1:] in ("lt", "ge") else (b, a)
        return [g.lt(a, b) if name[1:] in ("lt", "gt") else g.sub(1, g.lt(a, b))]

    def math_absf(self, op, x, env): return [self.graph.low(31, x[0])]
    def math_sqrt(self, op, x, env): return [self.graph.call("sqrt", x[0])]

    def math_roundeven(self, op, x, env):
        """From 2**23 on, every float is whole. Below, go through an integer and keep the sign, for -0.0."""
        g, (a,) = self.graph, x
        whole = g.call("from", g.call("to.i32.rne", a))
        return [g.ite(g.test("lt", g.low(31, a), binary32(2.0**23)), g.sub(g.low(31, whole), g.mul(1 << 31, g.lt(a, 0))), a)]
