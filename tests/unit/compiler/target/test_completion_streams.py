"""Two independent counted completion streams fuse into one loop and keep each stream's order."""

from dataclasses import replace

import pytest

from merlin.compiler.schedule.commands.ir import Call, Const, CommandSchedule, Loop, Stage, Var
from merlin.compiler.schedule.commands.primitives import NotApplicable
from merlin.compiler.target.common.loops.completion_events import (
    CompletionEffectEnvelope,
    CompletionEffectsAdapter,
    fuse_completion_streams,
    verify_stream_fusion,
)
from merlin.compiler.target.common.loops.configuration import ConfigurationEffects


def _stream(role, variable, local, passive, initial, passive_initial, output, passive_output, trips):
    memory = Stage("private", role * 16, 16, writes=True)
    body = (
        Call("consume", (("stream", Const(role)), ("tile", Var(variable))), awaits=(local,),
             stages=(replace(memory, writes=False),)),
        Call("fetch", (("stream", Const(role)), ("tile", Var(variable) + 1)), produces="next", stages=(memory,)),
    )
    return Loop(variable, trips, body, ((local, initial), (passive, passive_initial)), ("next", passive),
                (output, passive_output))


def _source(trips=3):
    return CommandSchedule("independent", (), (
        Call("fetch", (("stream", Const(0)), ("tile", Const(0))), produces="seed_a",
             stages=(Stage("private", 0, 16, writes=True),)),
        Call("fetch", (("stream", Const(1)), ("tile", Const(0))), produces="seed_b",
             stages=(Stage("private", 16, 16, writes=True),)),
        _stream(0, "i", "a", "b", "seed_a", "seed_b", "done_a", "start_b", trips),
        _stream(1, "j", "b", "a", "start_b", "done_a", "done_b", "final_a", trips),
        Call("finish", (("stream", Const(0)), ("tile", Const(trips))), awaits=("final_a",),
             stages=(Stage("private", 0, 16),)),
        Call("finish", (("stream", Const(1)), ("tile", Const(trips))), awaits=("done_b",),
             stages=(Stage("private", 16, 16),)),
    ))


def _effects(call, domains):
    role = call.arg("stream").value
    extents = [n for name, n in domains if name in ("i", "j")]
    if len(extents) != 1:
        raise ValueError("stream command requires one enclosing iteration domain")
    extent = extents[0]
    return CompletionEffectEnvelope(
        (*call.stages, Stage(f"output{role}", 0, extent + 1, writes=call.instr != "fetch"),
         Stage(f"input{role}", 0, extent + 1)),
        ConfigurationEffects(ordered=True), True, "none")


ADAPTER = CompletionEffectsAdapter(_effects, "test-callback", "exact-integer", "distinct-backing-arrays")


def test_independent_streams_fuse_and_revalidate():
    source = _source()
    result = fuse_completion_streams(source, ("i",), ADAPTER)
    assert result.revalidate(source, ADAPTER) == result.report
    assert len(result.kernel.body) == len(source.body) - 1
    fused = result.kernel.body[2]
    assert [call.arg("stream").value for call in fused.body] == [0, 0, 1, 1]
    assert result.report["static_commutation_pairs"] == 4 and result.report["counted_extent"] == 3


def _retile(call):
    return replace(call, args=tuple((name, Const(7) if name == "tile" else value) for name, value in call.args))


@pytest.mark.parametrize("change", [
    lambda a, b, c, d: (_retile(a), b, c, d),  # another address
    lambda a, b, c, d: (a, _retile(b), c, d),
    lambda a, b, c, d: (a, b, d, c),  # the second stream reads rows after they are loaded again
    lambda a, b, c, d: (a, b, c, replace(d, instr="consume")),
])  # fmt: skip
def test_the_checker_compares_the_commands_with_the_original(change):
    """Every one of these keeps the waits valid, so a checker that looks only at the waits accepts it."""
    source = _source()
    kernel = fuse_completion_streams(source, ("i",), ADAPTER).kernel
    assert verify_stream_fusion(source, kernel, ADAPTER)["commands"] == 16
    loop = kernel.body[2]
    broken = replace(kernel, body=(*kernel.body[:2], replace(loop, body=change(*loop.body)), *kernel.body[3:]))
    with pytest.raises(ValueError):
        verify_stream_fusion(source, broken, ADAPTER)


def test_the_checker_accepts_any_independent_order():
    source = _source()
    kernel = fuse_completion_streams(source, ("i",), ADAPTER).kernel
    loop = kernel.body[2]
    a, b, c, d = loop.body
    other = replace(kernel, body=(*kernel.body[:2], replace(loop, body=(c, d, a, b)), *kernel.body[3:]))
    assert verify_stream_fusion(source, other, ADAPTER)["commands"] == 16


def test_shared_backing_or_unequal_extents_refuse():
    source = _source()
    aliased = replace(ADAPTER, project=lambda call, domains: replace(
        _effects(call, domains), memory=(Stage("same", 0, 16, writes=True),)))
    with pytest.raises(NotApplicable):
        fuse_completion_streams(source, ("i",), aliased)
    second = source.body[3]
    changed = replace(source, body=(*source.body[:3], replace(second, extent=4), *source.body[4:]))
    with pytest.raises(NotApplicable, match="equal counted"):
        fuse_completion_streams(changed, ("i",), ADAPTER)
