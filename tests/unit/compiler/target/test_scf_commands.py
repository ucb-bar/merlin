# Migrated from merlin-full-model@e7df771e8: merlin/tests/infra/test_scf_commands.py
"""Real SCF transformations feed actual index/target command callbacks."""

from dataclasses import replace

import pytest

from tests.assertions import raises
from xdsl.dialects import arith, builtin, func, scf

from merlin.compiler.target.common.loops.scf_commands import SCHEMA, emit_scf_commands, materialize_scf_commands, scf_command_tensors, unroll_small_command_loops, verify_scf_commands
from merlin.compiler.schedule.commands.ir import Call, CommandSchedule, Loop, Ptr, Stage, TensorArg, Var, evaluate, instances, select


class ExecuteIndices:
    """Small test-only control interpreter; no library tensor implementation."""

    def op(self, name, a, b):
        return a + b if name == "add" else a * b

    def cmp(self, name, a, b):
        assert name == "eq"
        return a == b

    def select(self, test, a, b):
        return a if test else b

    def loop(self, low, high, step, body):
        for index in range(low, high, step):
            body(index)

    def pointer(self, base, offset):
        return base + offset


#: Distinct concrete byte addresses for a program's tensor arguments, in ABI order.
BASES = tuple((i + 1) << 32 for i in range(8))


def test_replay_reads_scheduled_addresses_from_scf_and_limits_dynamic_work():
    from merlin.compiler.target.common.loops.scf_commands import replay_scf_commands

    kernel = CommandSchedule("offsets", (TensorArg("data", (8,), "i8", "read"),),
                    (Loop("i", 3, (Call("load", (("src", Ptr("data", Var("i") * 2)),)),)),))
    module = materialize_scf_commands(kernel)
    assert replay_scf_commands(module) == [("load", {"src": ("data", n)}) for n in (0, 2, 4)]
    with raises(ValueError, contains="execution limit"):
        replay_scf_commands(module, max_operations=5)


def record(module, bases=None):
    """The SCF program's command stream; a pointer is its tensor's base plus its byte offset."""
    calls = []
    tensors = dict(zip(scf_command_tensors(module), BASES)) if bases is None else bases
    emit_scf_commands(module, ExecuteIndices(), lambda name, args, meta: calls.append((name, args)), tensors=tensors)
    return calls


def pointer_entry(kernel):
    """An LLVM builder taking one pointer per kernel tensor argument, its binding and its function type."""
    from xdsl.dialects import llvm

    from merlin.compiler.lower.host.builder import PTR, FnBuilder

    builder = FnBuilder([PTR] * len(kernel.args))
    tensors = dict(zip((t.name for t in kernel.args), builder.entry.args, strict=True))
    return builder, tensors, llvm.LLVMFunctionType([PTR] * len(kernel.args), llvm.LLVMVoidType())


def concrete_stream(kernel, bases):
    """The kernel IR's own stream, each ``ConcretePtr`` at ``bases[tensor] + offset``."""
    from merlin.compiler.schedule.commands.ir import ConcretePtr, concretize

    return [
        (call.instr, {k: bases[v.tensor] + v.offset if type(v) is ConcretePtr else v
                      for k, v in concretize(call, env).items()})
        for call, env in instances(kernel)
    ]


def scf_llvm(kernel, builder, lower, tensors):
    """Lower ``kernel`` through the checked SCF bridge into ``builder``."""
    from merlin.compiler.schedule.commands.counted_loops import FnBuilderIndexAdapter

    module = materialize_scf_commands(kernel)
    assert scf_command_tensors(module) == tuple(t.name for t in kernel.args)
    emit_scf_commands(module, FnBuilderIndexAdapter(builder), lambda name, args, meta: lower(name, args),
                      tensors=tensors)


def index_llvm(kernel, builder, lower, tensors):
    """Lower ``kernel`` through the raw counted-loop index emitter into ``builder``."""
    from merlin.compiler.schedule.commands.counted_loops import FnBuilderIndexAdapter, emit_index_program

    emit_index_program(kernel, FnBuilderIndexAdapter(builder), lower, tensors=tensors)


def native_streams(kernel, bases, tmp_path, emitters=None):
    """Compile the C emitter's function and each LLVM emitter's function; run all; return their streams.

    ``emitters`` maps a name to ``emit(kernel, builder, lower, tensors)``; the
    default is the SCF bridge and the raw index emitter. Every function links
    one recorder per instruction taking i64 indices and pointer operands as
    actual pointers, so each path's calls are the commands a target callback
    would receive, at the concrete tensor addresses in ``bases``. The result
    maps ``"c"`` and each emitter name to its stream.
    """
    import ctypes
    import subprocess

    from xdsl.dialects import llvm

    from merlin.compiler.dialects.xdsl_context import text as module_text
    from merlin.compiler.lower.host.builder import PTR, FnBuilder
    from merlin.compiler.lower.command_c import emit_c_function
    from merlin.compiler.schedule.commands.counted_loops import FnBuilderIndexAdapter
    from merlin.compiler.schedule.commands.ir import InstrDef, InstructionSet, Operand, Ptr
    from merlin.infra.toolchains import ToolNotFound, resolve

    try:
        tools = {tool: resolve(tool).path for tool in ("mlir-translate", "clang")}
    except ToolNotFound as missing:
        pytest.skip(f"native stream comparison needs {missing}")
    signatures = {}

    def collect(body):
        for statement in body:
            if type(statement) is Loop:
                collect(statement.body)
            else:
                assert not (statement.unit or statement.produces or statement.awaits)
                signatures.setdefault(statement.instr, tuple((k, type(v) is Ptr) for k, v in statement.args))

    collect(kernel.body)
    ids = {name: i for i, name in enumerate(signatures)}
    width = 1 + max((len(sig) for sig in signatures.values()), default=0)

    def recorder(name, sig):
        parameters = ", ".join(f"void *a{j}" if ptr else f"int64_t a{j}" for j, (_, ptr) in enumerate(sig))
        puts = " ".join(f"put((int64_t)(uintptr_t)a{j});" for j in range(len(sig)))
        return f"void cmd_{ids[name]}({parameters or 'void'}) {{ put({ids[name]}); {puts} }}\n"

    iset = InstructionSet(
        "stream-recorder",
        {name: InstrDef(name, tuple(Operand(k, "ptr" if ptr else "int") for k, ptr in sig),
                        render_c=lambda a, i=ids[name]: f"cmd_{i}({', '.join(a)});")
         for name, sig in signatures.items()},
        {"i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "f32": "float"},
        "/* recorded calls complete synchronously */",
    )
    names = tuple(t.name for t in kernel.args)
    parameters = ", ".join(f"void *p{i}" for i in range(len(names)))
    harness = tmp_path / "streams.c"
    harness.write_text(
        "#include <stdint.h>\n"
        f"int64_t merlin_log[{sum(1 for _ in instances(kernel)) * width}];\n"
        "int64_t merlin_used;\nstatic void put(int64_t v) { merlin_log[merlin_used++] = v; }\n"
        + "".join(recorder(name, sig) for name, sig in signatures.items())
        + emit_c_function(kernel, iset, symbol="emitted", index_bits=64)
        + f"void run_c({parameters}) {{ emitted({', '.join(f'p{i}' for i in range(len(names)))}); }}\n"
    )
    external = llvm.LinkageAttr("external")
    functions = []
    for entry, emit in (emitters or {"scf": scf_llvm, "index": index_llvm}).items():
        builder = FnBuilder([PTR] * len(names))
        bridge = FnBuilderIndexAdapter(builder)

        def lower(instruction, operands, builder=builder, bridge=bridge):
            pointers = dict(signatures[instruction])
            builder.add(llvm.CallOp(f"cmd_{ids[instruction]}", *(
                value if pointers[key] else bridge.value(value) for key, value in operands.items())))

        emit(kernel, builder, lower, dict(zip(names, builder.entry.args, strict=True)))
        functions.append(llvm.FuncOp(f"run_{entry}", llvm.LLVMFunctionType([PTR] * len(names), llvm.LLVMVoidType()),
                                     external, body=builder.finish()))
    lowered = builtin.ModuleOp([
        *(llvm.FuncOp(f"cmd_{ids[name]}", llvm.LLVMFunctionType([PTR if ptr else builtin.i64 for _, ptr in sig],
                                                                llvm.LLVMVoidType()), external)
          for name, sig in signatures.items()),
        *functions,
    ])
    lowered.verify()
    text, ir, library = (tmp_path / f"streams{suffix}" for suffix in (".mlir", ".ll", ".so"))
    # The printer production uses to hand LLVM-dialect text to mlir-translate.
    text.write_text(module_text(lowered))
    subprocess.run([tools["mlir-translate"], "--mlir-to-llvmir", str(text), "-o", str(ir)],
                   check=True, capture_output=True)
    subprocess.run([tools["clang"], "-O1", "-shared", "-fPIC", "-Wno-override-module", str(harness), str(ir),
                    "-o", str(library)], check=True, capture_output=True)
    compiled = ctypes.CDLL(str(library))
    used = ctypes.c_int64.in_dll(compiled, "merlin_used")
    by_id = {i: name for name, i in ids.items()}

    def run(entry):
        used.value = 0
        getattr(compiled, entry)(*(ctypes.c_void_p(bases[n]) for n in names))
        values = (ctypes.c_int64 * used.value).in_dll(compiled, "merlin_log")[:]
        stream, position = [], 0
        while position < len(values):
            name = by_id[values[position]]
            keys = [k for k, _ in signatures[name]]
            stream.append((name, dict(zip(keys, values[position + 1 : position + 1 + len(keys)], strict=True))))
            position += 1 + len(keys)
        return stream

    return {f.sym_name.data.removeprefix("run_"): run(f.sym_name.data) for f in functions} | {"c": run("run_c")}


def test_existing_scf_unroller_changes_actual_ir_but_preserves_every_index_and_tail():
    kernel = CommandSchedule(
        "tail",
        (),
        (
            Loop(
                "m",
                3,
                (
                    Loop(
                        "k",
                        2,
                        (
                            Call(
                                "consume",
                                (
                                    ("offset", Var("m") * 7 + Var("k") * 3),
                                    ("width", select("k", 1, 1, 3)),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    original = materialize_scf_commands(kernel)
    transformed = unroll_small_command_loops(original)
    assert sum(type(op) is scf.ForOp for op in original.walk()) == 2
    assert sum(type(op) is scf.ForOp for op in transformed.walk()) == 1
    expected = [(c.instr, {n: evaluate(v, env) for n, v in c.args}) for c, env in instances(kernel)]
    assert record(original) == record(transformed) == expected
    assert verify_scf_commands(original)["command_ir_sha256"] != verify_scf_commands(transformed)["command_ir_sha256"]


def async_kernel(*, hazard=False, wait=True):
    first = Stage("private", 0, 4, writes=True)
    other = Stage("private", 0 if hazard else 4, 4, writes=True)
    operations = [
        Call("fetch", (("source", Var("i")),), "load", "input_ready", stages=(first,)),
        Call("independent", (), "compute", stages=(other,)),
    ]
    if wait:
        operations.append(
            Call("consume", (), "compute", awaits=("input_ready",), stages=(replace(first, writes=False),))
        )
    return CommandSchedule("overlap", (), (Loop("i", 2, tuple(operations)),))


def test_event_ssa_and_private_lifetimes_survive_actual_unrolling_and_execution():
    original = materialize_scf_commands(async_kernel())
    transformed = unroll_small_command_loops(original)
    assert any(v.type.name == "runtime.event" for op in transformed.walk() for v in op.results)
    for module in (original, transformed):
        device = {"ready": False, "independent": 0, "consumed": []}

        def lower(name, args, metadata):
            assert metadata.unit in ("load", "compute")
            assert metadata.stages
            if name == "fetch":
                device["ready"] = False
                return args["source"]
            if name == "independent":
                assert not device["ready"]
                device["independent"] += 1
            else:
                assert device["ready"]
                device["consumed"].append(device["value"])

        def complete(handles):
            assert len(handles) == 1
            device.update(ready=True, value=handles[0])

        emit_scf_commands(module, ExecuteIndices(), lower, await_events=complete)
        assert device["consumed"] == [0, 1] and device["independent"] == 2


@pytest.mark.parametrize(
    "options,message", [({"hazard": True}, "private rows reused"), ({"wait": False}, "every launched event")]
)
def test_bad_async_lifetime_refuses_before_target_callbacks(options, message):
    with raises(ValueError, contains=message):
        materialize_scf_commands(async_kernel(**options))


def test_joint_readiness_keeps_independent_last_reads():
    from merlin.compiler.target.common.loops.scf_commands import describe_scf_commands

    data = Stage("tile_storage", 32, 8)
    metadata = Stage("metadata_storage", 0, 4)
    write_data, write_metadata = replace(data, writes=True), replace(metadata, writes=True)
    commands = (
        Call("pack", (), unit="producer", produces="packed", stages=(write_data, write_metadata)),
        Call("read_data", (), unit="compute", produces="data_done", awaits=("packed",), stages=(data,)),
        Call("read_metadata", (), unit="consumer", produces="metadata_done", awaits=("packed",), stages=(metadata,)),
        Call("reuse_data", (), unit="producer", awaits=("data_done",), stages=(write_data,)),
        Call("reuse_metadata", (), unit="producer", awaits=("metadata_done",), stages=(write_metadata,)),
    )
    module = materialize_scf_commands(CommandSchedule("packed", (), (Loop("i", 2, commands),)))
    report = describe_scf_commands(module)
    first, data_read, _, data_write, _ = report["commands"]
    assert data_read["awaits"][0]["ssa"] == {"operation": first["operation"], "result": 0}
    assert data_write["awaits"][0]["ssa"] == {"operation": data_read["operation"], "result": 0}
    assert data_write["intervals"] == [
        {"backing": "tile_storage", "first": 32, "end": 40, "access": "write", "bank": None}
    ]
    wrong = (*commands[:-1], replace(commands[-1], awaits=("data_done",)))
    with raises(ValueError, contains="metadata_storage[0, 4) is still live until metadata_done"):
        materialize_scf_commands(CommandSchedule("packed", (), (Loop("i", 2, wrong),)))


def test_inspection_follows_event_ssa_across_both_loop_boundaries():
    from merlin.compiler.target.common.loops.completion_events import CARRIED_EVENTS
    from merlin.compiler.target.common.loops.scf_commands import describe_scf_commands, verify_scf_materialization

    issue = Call("issue", (), unit="load", produces="seed")
    repeat = Call("issue", (), unit="load", produces="next", awaits=("incoming",))
    loop = Loop("i", 2, (repeat,), iter_args=(("incoming", "seed"),), yields=("next",), results=("final",))
    wait = Call("wait", (), awaits=("final",))
    kernel = CommandSchedule("carry", (), (issue, loop, wait))
    module = materialize_scf_commands(kernel)
    carried = next(op for op in module.walk() if isinstance(op, scf.ForOp))
    assert isinstance(carried.attributes[CARRIED_EVENTS], builtin.DictionaryAttr)
    report = describe_scf_commands(module)

    _, repeated, outside = report["commands"]
    block_argument = repeated["awaits"][0]["ssa"]
    loop_result = outside["awaits"][0]["ssa"]
    assert block_argument == {"loop": loop_result["operation"], "iter_arg": 0}
    assert loop_result["result"] == 0
    assert report["loop_carried_completion"]["counted_loop_summaries"] == 1
    assert report["target_execution"] == "NOT_ESTABLISHED"
    verify_scf_materialization(module, kernel)
    carried.attributes[CARRIED_EVENTS] = builtin.StringAttr('{"inputs":["incoming"],"results":["final"]}')
    with raises(ValueError, contains="malformed lexical completion loop bindings"):
        describe_scf_commands(module)


def test_qualified_completion_checks_the_seed_and_carried_launch():
    from merlin.compiler.schedule.commands.ir import call
    from merlin.compiler.schedule.machine import Machine, Sync
    from merlin.compiler.target.common.loops.scf_commands import verify_scf_completion

    machine = Machine("device", "explicit", syncs=(
        Sync("wait", "completion", scope="channel", producers=("copy",),
             producer_requirements=(("copy", "size % quantum == 0", ("size", "quantum")),),
             constants=(("quantum", 4),), scope_domains=(("wait", 0, 3, 1), ("copy", 0, 2, 1))),
        Sync("delay", "issue"),
    ))
    seed = call("copy", channel=2, size=8, produces="seed")
    wait = call("wait", channel=2, awaits="incoming")
    launch = call("copy", channel=2, size=8, produces="next")
    loop = Loop("i", 3, (wait, launch), (("incoming", "seed"),), ("next",), ("final",))
    finish = call("wait", channel=2, awaits="final")

    def check(*statements):
        module = materialize_scf_commands(CommandSchedule("transfer", (), statements))
        return verify_scf_completion(module, machine)["completion_binding"]

    report = check(seed, loop, finish)
    assert len(report["checked_launch_wait_pairs"]) == 4
    assert {row["scope_value"] for row in report["checked_launch_wait_pairs"]} == {2}
    assert report["visibility"] == "NOT_ESTABLISHED"
    with raises(ValueError, contains="same qualified channel"):
        check(seed, replace(loop, body=(wait, call("copy", channel=3, size=8, produces="next"))), finish)
    with raises(ValueError, contains="no qualified launch"):
        check(seed, replace(loop, body=(wait, call("copy", channel=2, size=7, produces="next"))), finish)
    with raises(ValueError, contains="no qualified full completion"):
        check(seed, loop, replace(finish, instr="delay"))
    for channel, rejected in ((3, "copy"), (4, "wait")):
        invalid = call("copy", channel=channel, size=8, produces="seed")
        matching_wait = call("wait", channel=channel, awaits="seed")
        with raises(ValueError, contains=f"{rejected}: channel is outside"):
            check(invalid, matching_wait)


def test_event_callbacks_cannot_be_omitted_or_return_no_handle():
    module = materialize_scf_commands(async_kernel())
    calls = []
    with raises(ValueError, contains="actual target completion"):
        emit_scf_commands(module, ExecuteIndices(), lambda *a: calls.append(a))
    assert not calls
    with raises(ValueError, contains="did not return"):
        emit_scf_commands(module, ExecuteIndices(), lambda *a: None, await_events=lambda h: None)


@pytest.mark.parametrize("mutation", ["unknown_op", "wrong_event", "persistent", "overflow", "event_escape"])
def test_unknown_semantics_and_missing_dependencies_refuse(mutation):
    if mutation == "persistent":
        kernel = CommandSchedule("bad", (), (Call("set", (), sets=(("state", 1),)),))
    elif mutation == "overflow":
        kernel = CommandSchedule("bad", (), (Loop("i", 3, (Call("step", (("value", Var("i") * (1 << 62)),)),)),))
    elif mutation == "event_escape":
        kernel = CommandSchedule(
            "bad", (), (Call("launch", (), produces="event"), Loop("i", 2, (Call("wait", (), awaits=("event",)),)))
        )
    else:
        module = materialize_scf_commands(async_kernel())
        if mutation == "unknown_op":
            block = next(op for op in module.walk() if type(op) is func.FuncOp and op.body.blocks).body.block
            block.insert_op_before(arith.SubiOp(block.first_op.result, block.first_op.result), block.last_op)
        else:
            consumer = next(
                op
                for op in module.walk()
                if type(op) is func.CallOp and op.arguments and op.arguments[-1].type.name == "runtime.event"
            )
            data = consumer.attributes[SCHEMA].data
            consumer.attributes[SCHEMA] = builtin.DictionaryAttr(
                dict(data, awaits=builtin.ArrayAttr((builtin.StringAttr("other"),)))
            )
        with pytest.raises(ValueError):
            verify_scf_commands(module)
        return
    with pytest.raises(ValueError):
        materialize_scf_commands(kernel)


def test_huge_loop_stays_counted_and_budget_refusal_preserves_original():
    kernel = CommandSchedule("huge", (), (Loop("i", 1_000_000, (Call("step", (("index", Var("i")),)),)),))
    module = materialize_scf_commands(kernel)
    original = verify_scf_commands(module)
    result = unroll_small_command_loops(module)
    assert sum(type(op) is func.CallOp for op in result.walk()) == 1
    assert sum(type(op) is scf.ForOp for op in result.walk()) == 1
    with raises(ValueError, contains="operation budget"):
        unroll_small_command_loops(module, max_operations=1)
    assert verify_scf_commands(module) == original


@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 5, 7), (9, 13, 7), (8, 8, 8)])
@pytest.mark.parametrize("prefetch", [False, True])
def test_periodic_dense_uses_exact_original_macro_operands_after_scf_transform(shape, prefetch):
    from merlin.compiler.schedule.commands.counted_loops import emit_index_program
    from merlin.compiler.target.systolic.dense.staged import build_periodic_staged_dense, verify_periodic_staged_dense
    from merlin.compiler.target.systolic.dense.staged import StagedDenseContract, StagedDenseProblem

    contract = StagedDenseContract(
        "selected-test-hardware",
        "selected-test-software",
        "signed-ordered",
        "conditional-test-adapter",
        4,
        16,
        4,
        8,
        32,
        32,
        "read_at_compute_consume",
        "data_commands_preserve_pending_descriptor",
        "raw_accumulator_identity",
        True,
        True,
        False,
    )
    problem = StagedDenseProblem(*shape)
    kernel = build_periodic_staged_dense(problem, contract, prefetch=prefetch)
    verify_periodic_staged_dense(kernel, problem, contract, prefetch=prefetch)
    expected = []
    tensors = dict(zip((t.name for t in kernel.args), BASES))
    emit_index_program(kernel, ExecuteIndices(), lambda name, args: expected.append((name, args)), tensors=tensors)
    actual = unroll_small_command_loops(materialize_scf_commands(kernel))
    assert record(actual) == expected


def test_print_parse_preserves_real_event_edges_and_full_stage_payload():
    from xdsl.context import Context
    from xdsl.parser import Parser

    from merlin.compiler.dialects import runtime

    module = unroll_small_command_loops(materialize_scf_commands(async_kernel()))
    context = Context()
    for dialect in (builtin.Builtin, arith.Arith, func.Func, scf.Scf, runtime.get_dialect()):
        context.load_dialect(dialect)
    parsed = Parser(context, str(module)).parse_module()
    assert verify_scf_commands(parsed) == verify_scf_commands(module)


@pytest.mark.parametrize("extent,batch", [(2, 2), (3, 2), (8, 4), (9, 4), (1_000_000, 4)])
def test_issue_groups_partition_actual_control_without_expanding_runtime_iterations(extent, batch):
    from merlin.compiler.target.common.loops.scf_commands import ISSUE_GROUP, group_scf_command_loops

    kernel = CommandSchedule("queued", (), (Loop("i", extent, (Call("paired_compute", (("index", Var("i")),)),)),))
    module = materialize_scf_commands(kernel)
    grouped = group_scf_command_loops(module, lambda op: True, max_issues=batch, contract_sha256="a" * 64)
    assert sum(type(op) is func.CallOp for op in grouped.walk()) <= 2
    assert sum(ISSUE_GROUP in op.attributes for op in grouped.walk()) <= 2
    if extent < 100:
        observed, boundaries = [], []
        emit_scf_commands(
            grouped,
            ExecuteIndices(),
            lambda name, args, meta: observed.append(args["index"]),
            enter_issue_group=lambda op: boundaries.append("enter"),
            exit_issue_group=lambda op: boundaries.append("complete"),
        )
        assert observed == list(range(extent))
        assert boundaries == [item for _ in range((extent + batch - 1) // batch) for item in ("enter", "complete")]


def test_queue_completion_is_real_and_missing_hooks_never_erase_group_semantics():
    from merlin.compiler.target.common.loops.scf_commands import group_scf_command_loops

    kernel = CommandSchedule("queued", (), (Loop("i", 7, (Call("paired_compute", (("value", Var("i") + 1),)),)),))
    grouped = group_scf_command_loops(
        materialize_scf_commands(kernel), lambda op: True, max_issues=2, contract_sha256="a" * 64
    )
    calls = []
    with raises(ValueError, contains="actual target entry/completion"):
        emit_scf_commands(grouped, ExecuteIndices(), lambda *a: calls.append(a))
    assert not calls
    state = {"active": False, "pending": [], "acc": 0, "drains": 0}

    def enter(op):
        assert not state["active"] and not state["pending"]
        state["active"] = True

    def lower(name, args, meta):
        assert state["active"]
        state["pending"].append(args["value"])
        assert len(state["pending"]) <= 2

    def complete(op):
        assert state["active"]
        for value in state["pending"]:
            state["acc"] += value
        state.update(active=False, pending=[], drains=state["drains"] + 1)

    emit_scf_commands(grouped, ExecuteIndices(), lower, enter_issue_group=enter, exit_issue_group=complete)
    assert state == {"active": False, "pending": [], "acc": 28, "drains": 4}
    with raises(ValueError, contains="do not erase target region"):
        unroll_small_command_loops(grouped)


@pytest.mark.parametrize("control", ["missing_contract", "selector_mutation", "malformed_marker"])
def test_issue_group_selection_and_contract_cannot_drift(control):
    from merlin.compiler.target.common.loops.scf_commands import ISSUE_GROUP, group_scf_command_loops

    kernel = CommandSchedule("queued", (), (Loop("i", 3, (Call("compute", (("i", Var("i")),)),)),))
    module = materialize_scf_commands(kernel)
    if control == "missing_contract":
        with raises(ValueError, contains="selected contract"):
            group_scf_command_loops(module, lambda op: True, max_issues=2, contract_sha256="unknown")
    elif control == "selector_mutation":

        def bad_selector(op):
            module.attributes[SCHEMA] = builtin.StringAttr("changed")
            return True

        with raises(ValueError, contains="selection changed"):
            group_scf_command_loops(module, bad_selector, max_issues=2, contract_sha256="a" * 64)
    else:
        grouped = group_scf_command_loops(module, lambda op: True, max_issues=2, contract_sha256="a" * 64)
        loop = next(op for op in grouped.walk() if ISSUE_GROUP in op.attributes)
        loop.attributes[ISSUE_GROUP] = builtin.DictionaryAttr(
            {"max_issues": builtin.IntegerAttr(2, builtin.i64), "contract_sha256": builtin.StringAttr("unknown")}
        )
        with raises(ValueError, contains="malformed"):
            verify_scf_commands(grouped)


@pytest.mark.parametrize("order", [("group", "unroll"), ("unroll", "group")])
def test_real_transform_orders_preserve_commands_and_completion_regions(order):
    from merlin.compiler.target.common.loops.scf_commands import group_scf_command_loops

    kernel = CommandSchedule("ordered", (), (
        Loop("load", 2, (Call("fetch", (("i", Var("load")),)),)),
        Loop("compute", 4, (Call("paired_compute", (("i", Var("compute")),)),)),
    ))
    original = materialize_scf_commands(kernel)
    actual = original

    def compute_loop(loop):
        return any(type(op) is func.CallOp and
                   op.attributes[SCHEMA].data["instruction"].data == "paired_compute"
                   for op in loop.body.block.ops)

    for transform in order:
        before = verify_scf_commands(actual)["command_ir_sha256"]
        if transform == "group":
            actual = group_scf_command_loops(actual, compute_loop, max_issues=2, contract_sha256="a" * 64)
        else:
            actual = unroll_small_command_loops(actual, preserve_issue_groups=True)
        assert verify_scf_commands(actual)["command_ir_sha256"] != before
    calls, completions = [], []
    emit_scf_commands(actual, ExecuteIndices(), lambda name, args, meta: calls.append((name, args)),
                      enter_issue_group=lambda op: completions.append("enter"),
                      exit_issue_group=lambda op: completions.append("complete"))
    assert calls == record(original)
    assert completions == ["enter", "complete"] * 2
    assert verify_scf_commands(original)["command_ir_sha256"] == verify_scf_commands(
        materialize_scf_commands(kernel))["command_ir_sha256"]


@pytest.mark.parametrize("cut,expected", [(5, [16, 7, 16]), (6, [16, 16, 16]), (11, [16, 16, 16])])
@pytest.mark.parametrize("swap", [False, True])
def test_stepped_loop_preserves_tail_select_in_counted_replay(cut, expected, swap):
    from merlin.compiler.target.common.loops.scf_commands import read_scf_commands, replay_scf_commands

    width = select(Var("tile"), cut, 7, 16)
    kernel = CommandSchedule("tail", (), (Loop("tile", 11, (Call("load", (("width", width),)),)),))
    module = materialize_scf_commands(kernel)
    loop = next(op for op in module.walk() if isinstance(op, scf.ForOp))
    loop.lb.owner.properties["value"] = builtin.IntegerAttr(2, builtin.i64)
    loop.step.owner.properties["value"] = builtin.IntegerAttr(3, builtin.i64)
    if swap:
        cmp = next(op for op in module.walk() if isinstance(op, arith.CmpiOp))
        cmp.set_operands((cmp.rhs, cmp.lhs))
    normalized = materialize_scf_commands(read_scf_commands(module))
    assert replay_scf_commands(normalized) == replay_scf_commands(module) == [("load", {"width": n}) for n in expected]


def test_counted_readback_rejects_boolean_arithmetic_cleanly():
    from merlin.compiler.target.common.loops.scf_commands import read_scf_commands

    width = select(Var("tile"), 1, 7, 16)
    kernel = CommandSchedule("tail", (), (Loop("tile", 2, (Call("load", (("width", width),)),)),))
    module = materialize_scf_commands(kernel)
    choice = next(op for op in module.walk() if isinstance(op, arith.SelectOp))
    flag = arith.AddiOp(choice.cond, choice.cond)
    choice.parent_block().insert_op_before(flag, choice)
    choice.set_operands((flag.result, choice.lhs, choice.rhs))
    with raises(ValueError, contains="i64 indices"):
        read_scf_commands(module)
