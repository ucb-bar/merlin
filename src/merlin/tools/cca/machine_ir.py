"""Project a generated machine dialect routine onto its ordered command operands."""

from xdsl.dialects import arith, builtin, func, llvm, scf
from xdsl.interpreter import Interpreter, InterpreterFunctions, impl, register_impls
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.builtin import scalar_attr
from xdsl.interpreters.func import FuncFunctions
from xdsl.interpreters.scf import ScfFunctions
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.contracts.isa.encoding import decode, decode_payload
from merlin.contracts.isa.policy import forbidden, refuse


@register_impls
class _CommandFunctions(InterpreterFunctions):
    def __init__(self, commands, record, budget):
        self.commands = commands
        self.record = record
        self.budget = budget

    @impl(llvm.PtrToIntOp)
    def ptr_to_int(self, interpreter, op, args):
        return (scalar_attr(args[0], op.output.type, interpreter.index_bitwidth),)

    @impl(func.CallOp)
    def command(self, interpreter, op, args):
        site = int(op.callee.root_reference.data)
        self.record(site, self.commands[site], tuple(arg.value.data for arg in args))
        return ()

    @impl(scf.ForOp)
    def counted_loop(self, interpreter, op, args):
        first, end, step = (arg.value.data for arg in args)
        if step <= 0:
            raise ValueError("machine IR loop must advance")
        for i in range(first, end, step):
            self.budget -= 1
            if self.budget < 0:
                raise ValueError("machine IR exceeds the lift's scalar step bound")
            induction = scalar_attr(i, op.lb.type, interpreter.index_bitwidth)
            interpreter.run_ssacfg_region(op.body, (induction,))
        return ()


_SCALAR = (
    arith.ConstantOp, arith.AddiOp, arith.SubiOp, arith.MuliOp, arith.CmpiOp,
    arith.SelectOp, arith.IndexCastOp, llvm.PtrToIntOp, scf.ForOp, scf.YieldOp, func.ReturnOp,
)


def replay(text, design, target, entry, bases, record, *, budget):
    """Interpret the counted scalar envelope and read generated operations using the spec encoder."""
    from merlin.contracts.dialects.machine import encode_operation, operations

    module = ir.parse(text, dialects=(llvm.LLVM,))
    module.verify()
    (routine,) = (op for op in module.body.block.ops
                  if isinstance(op, func.FuncOp) and op.sym_name.data == entry and op.body.blocks)
    if (len(routine.body.blocks) != 1 or len(routine.body.block.args) != len(bases)
            or any(arg.type != llvm.LLVMPointerType() for arg in routine.body.block.args)
            or routine.function_type.outputs.data):
        raise ValueError("machine IR does not expose the selected routine's bare-pointer ABI")

    instructions = design.isa["instructions"]
    catalog, policy = operations(design), forbidden(design)
    prefix, commands = design.name + "_isa.", {}
    for site, op in enumerate(list(routine.walk())[1:]):
        if isinstance(op, _SCALAR):
            if (isinstance(op, scf.ForOp) and (op.iter_args or len(op.body.blocks) != 1)
                    or isinstance(op, (scf.YieldOp, func.ReturnOp)) and op.operands):
                raise ValueError("machine IR carries values out of a loop or routine")
            continue
        name = ir.op_name(op)
        if isinstance(op, llvm.InlineAsmOp):
            if (op.asm_string.data != "fence" or op.constraints.data != "~{memory}"
                    or op.operands or op.results or op.has_side_effects is None):
                raise ValueError("machine IR contains inline assembly other than a full fence")
            command = None
        else:
            row = catalog.get(name.removeprefix(prefix)) if name.startswith(prefix) else None
            if (row is None or op.results or op.regions or op.successors
                    or any(value.type != builtin.i64 for value in op.operands)):
                raise ValueError(f"unsupported machine IR operation {name}")
            raw = encode_operation(instructions, row,
                                   {key: op.attributes[key].value.data for key in row["attributes"]})
            word = raw.pop("word")
            pattern = target.classify(word)
            if pattern is None or target.layouts[pattern.name].spec != row["mode"]:
                raise ValueError(f"{name} does not bind to the selected RTL decoder")
            refuse(policy, (row["mode"],), "CCA machine IR")
            layout = target.layouts[pattern.name]
            enabled = {key: (low, width) for key, (low, width, enable) in layout.registers.items()
                       if enable is None or word >> enable & 1}
            if layout.writes and any(enable is None or word >> enable & 1 for _, _, enable in layout.writes):
                raise ValueError(f"{name} may return a scalar accelerator result")
            if op.operands and set(enabled) != raw.keys():
                raise ValueError(f"{name} has unsupported runtime register operands")
            # LLVM may assign new indices only to the registers it uses for SSA operands.
            register_bits = sum(((1 << width) - 1) << low for low, width in enabled.values()) if op.operands else 0
            if not op.operands and any(word >> low & ((1 << width) - 1) for low, width in enabled.values()):
                raise ValueError(f"{name} reads a register without an SSA operand")
            if decode(instructions, word)[0] != row["mode"]:
                raise ValueError(f"{name} encodes a shadowed instruction")
            mode = next(i for i in instructions if i["id"] == row["mode"])
            command = pattern.name, mode, row["payload"], word, register_bits, tuple(raw), tuple(enabled)
        commands[site] = command
        Rewriter.replace_op(op, func.CallOp(str(site), op.operands, []))

    interpreter = Interpreter(module, index_bitwidth=target.machine.xlen)
    for functions in (ArithFunctions(), ScfFunctions(), FuncFunctions(), _CommandFunctions(commands, record, budget)):
        interpreter.register_implementations(functions, override=True)
    interpreter.call_op(routine, tuple(bases))


def match(command, args, target, word, event):
    """Match one machine occurrence to the independently lifted word and operands."""
    if command is None:
        return word == 0x0FF0000F and not event["operands"] and event["name"] == "fence"
    name, mode, form, expected, register_bits, registers, enabled = command
    values = (dict(zip(registers, (value & target.machine.mask for value in args), strict=True))
              if args else dict.fromkeys(enabled, 0))
    return (word & ~register_bits == expected & ~register_bits and event["name"] == name
            and {r: operand["value"] for r, operand in event["operands"].items()} == values
            and (form is None or decode_payload(mode, values)[0] == form == event["form"]))
