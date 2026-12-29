# Migrated from merlin-full-model@e7df771e8: merlin/tests/infra/test_configuration_loops.py
"""Persistent configuration loop motion checked by independent state execution."""

from dataclasses import replace

import pytest

from merlin.compiler.schedule.commands.ir import Call, Const, CommandSchedule, Loop, Ptr, Scaled, TensorArg, Var, check_structure, evaluate
from merlin.compiler.target.common.loops.configuration import ConfigurationAdapter, ConfigurationEffects, ConfigurationUnavailable
from merlin.compiler.target.common.loops.configuration_loops import hoist_loop_configuration, verify_loop_configuration_rewrite


def setup(value=7):
    return Call("setup", (("value", Const(value)),))


def project(call):
    if call.instr == "setup":
        value = call.arg("value")
        # A dynamic value is not an independently decoded constant setup.
        return (
            ConfigurationEffects(writes=(("mode", value.value),), ordered=True, pure_write=True)
            if type(value) is Const
            else None
        )
    if call.instr == "compute":
        return ConfigurationEffects(reads=(("mode", 7),), ordered=True)
    if call.instr == "reset":
        return ConfigurationEffects(clobbers=("mode",), ordered=True)
    if call.instr == "pulse":
        return ConfigurationEffects(ordered=True)  # Has no configuration effect, but is NOT a pure write.
    return None


ADAPTER = ConfigurationAdapter(project, "neutral-persistent-registers", "independent-test-state-machine-only")


def run(kernel):
    state, observations, counts = {"mode": -191}, [], {"setup": 0, "compute": 0, "reset": 0, "pulse": 0}

    def execute(body, indices):
        for op in body:
            if type(op) is Loop:
                for i in range(op.extent):
                    execute(op.body, {**indices, op.var: i})
            else:
                values = {key: evaluate(expr, indices) for key, expr in op.args}
                if op.instr == "setup":
                    state["mode"] = values["value"]
                elif op.instr == "compute":
                    observations.append((state["mode"], values.get("address", 0)))
                elif op.instr in ("reset", "unknown"):
                    state["mode"] = -312
                elif op.instr == "pulse":
                    observations.append(("pulse", state["mode"]))
                counts[op.instr] = counts.get(op.instr, 0) + 1

    execute(kernel.body, {})
    return state, observations, counts


@pytest.mark.parametrize("extent,stride", [(3, 4), (17, 16), (33, 64)])
def test_real_loop_execution_preserves_state_and_observations_with_fewer_setups(extent, stride):
    original = CommandSchedule(
        "commands",
        (),
        (Loop("i", extent, (setup(), Call("compute", (("address", Var("i") * stride),)))), Call("compute", ())),
    )
    result = hoist_loop_configuration(original, ADAPTER)
    before, after = run(original), run(result.kernel)
    assert before[:2] == after[:2]
    assert before[2]["setup"] == extent and after[2]["setup"] == 1
    assert result.report["removed_dynamic_configuration_calls"] == extent - 1
    assert result.kernel.body[0] == setup()
    cloned = replace(result.kernel, body=(replace(result.kernel.body[0]), *result.kernel.body[1:]))
    verify_loop_configuration_rewrite(original, cloned, ADAPTER)


def test_nested_loops_never_assume_unknown_initial_state():
    original = CommandSchedule(
        "nested",
        (),
        (
            Loop(
                "outer",
                7,
                (Loop("inner", 11, (setup(), Call("compute", (("address", Var("outer") * 32 + Var("inner")),)))),),
            ),
        ),
    )
    result = hoist_loop_configuration(original, ADAPTER)
    assert run(original)[:2] == run(result.kernel)[:2]
    assert run(result.kernel)[2]["setup"] == 7
    assert result.report["removed_dynamic_configuration_calls"] == 70
    disabled = hoist_loop_configuration(original, ADAPTER, enabled=False)
    assert disabled.kernel == original


@pytest.mark.parametrize("barrier", [Call("unknown", ()), Call("reset", ()), setup(9)])
def test_unknown_or_clobbering_body_preserves_setup_on_every_iteration(barrier):
    original = CommandSchedule("hazards", (), (Loop("i", 8, (setup(), Call("compute", ()), barrier)),))
    result = hoist_loop_configuration(original, ADAPTER)
    assert result.kernel == original
    assert result.report["hoisted_static_calls"] == 0
    illegal = replace(original, body=(setup(), replace(original.body[0], body=original.body[0].body[1:])))
    with pytest.raises(ValueError, match="invariant|unknown"):
        verify_loop_configuration_rewrite(original, illegal, ADAPTER)


def test_pulse_with_known_configuration_effects_is_never_hoisted():
    original = CommandSchedule("pulse", (), (Loop("i", 7, (Call("pulse", ()), setup(), Call("compute", ()))),))
    result = hoist_loop_configuration(original, ADAPTER)
    assert result.kernel == original and run(result.kernel)[2]["pulse"] == 7


@pytest.mark.parametrize("mutation", ["value", "domain", "drop", "extra", "compute"])
def test_independent_verifier_rejects_changed_actual_call_or_loop(mutation):
    source = CommandSchedule("checked", (), (Loop("i", 9, (setup(), Call("compute", ()))),))
    actual = hoist_loop_configuration(source, ADAPTER).kernel
    if mutation == "value":
        actual = replace(actual, body=(setup(8), actual.body[1]))
    elif mutation == "domain":
        actual = replace(actual, body=(actual.body[0], replace(actual.body[1], extent=8)))
    elif mutation == "drop":
        actual = replace(actual, body=(replace(actual.body[1], body=()),))
    elif mutation == "extra":
        actual = replace(actual, body=(*actual.body, setup()))
    else:
        actual = replace(actual, body=(actual.body[0], replace(actual.body[1], body=(Call("pulse", ()),))))
    with pytest.raises(ValueError):
        verify_loop_configuration_rewrite(source, actual, ADAPTER)


def test_annotation_and_static_budget_cannot_be_erased():
    annotated = CommandSchedule("dependency", (), (Loop("i", 4, (replace(setup(), produces="ready"), Call("compute", ()))),))
    with pytest.raises(ValueError):
        hoist_loop_configuration(annotated, ADAPTER)
    ordinary = CommandSchedule("bounded", (), (Loop("i", 4, (setup(), Call("compute", ()))),))
    with pytest.raises(ConfigurationUnavailable, match="budget"):
        hoist_loop_configuration(ordinary, ADAPTER, max_calls=1)


def test_zero_trip_loop_is_not_speculated():
    original = CommandSchedule("empty", (), (Loop("i", 0, (setup(), Call("compute", ()))),))
    assert check_structure(original)
    with pytest.raises(ValueError):
        hoist_loop_configuration(original, ADAPTER)


def test_changed_actual_effect_projection_cannot_inherit_original_legality():
    source_call = setup()
    source = CommandSchedule("effect_custody", (), (Loop("i", 9, (source_call, Call("compute", ()))),))
    actual = hoist_loop_configuration(source, ADAPTER).kernel
    clone = replace(actual.body[0])
    actual = replace(actual, body=(clone, actual.body[1]))
    foreign = replace(ADAPTER, project=lambda call: None if call is clone else project(call))
    with pytest.raises(ValueError, match="effects"):
        verify_loop_configuration_rewrite(source, actual, foreign)


def test_pointer_valued_setup_retains_its_original_scope():
    pointer_call = Call("setup", (("value", Ptr("input", Var("i"))),))
    source = CommandSchedule(
        "pointer", (TensorArg("input", (64,), "i8", "read"),), (Loop("i", 7, (pointer_call, Call("compute", ()))),)
    )
    adapter = replace(
        ADAPTER,
        project=lambda call: (
            ConfigurationEffects(writes=(("mode", 7),), ordered=True, pure_write=True)
            if call is pointer_call
            else project(call)
        ),
    )
    result = hoist_loop_configuration(source, adapter)
    assert result.kernel == source


@pytest.mark.parametrize("position", ["args", "sets", "assumes"])
def test_retained_floating_values_are_bit_exact(position):
    call = Call("unknown", (), **({position: (("scale", -0.0),)} if position != "args" else {}))
    if position == "args":
        call = replace(call, args=(("scale", -0.0),))
    original = CommandSchedule("floating", (), (call,))
    changed = replace(call, **{position: (("scale", 0.0),)})
    with pytest.raises(ValueError, match="retained"):
        verify_loop_configuration_rewrite(original, replace(original, body=(changed,)), ADAPTER)


@pytest.mark.parametrize("position", ["loops", "args", "sets"])
def test_depth_budget_runs_before_hashing_or_recursive_structure_validation(position):
    body = (Call("unknown", ()),)
    if position == "loops":
        for i in range(1200):
            body = (Loop(f"i{i}", 1, body),)
    else:
        value = Const(0)
        for _ in range(1200):
            value = Scaled(value, 1)
        body = (replace(Call("unknown", ()), **{position: (("scale", value),)}),)
    original = CommandSchedule("bounded", (), body)
    with pytest.raises(ConfigurationUnavailable, match="budget"):
        hoist_loop_configuration(original, ADAPTER)
    with pytest.raises(ConfigurationUnavailable, match="budget"):
        verify_loop_configuration_rewrite(original, original, ADAPTER)


def test_identical_later_writes_preserve_hoisted_values_and_all_observations():
    source = CommandSchedule(
        "same_value",
        (),
        (
            Loop(
                "outer",
                5,
                (
                    setup(),
                    Call("compute", ()),
                    Loop("inner", 3, (setup(), Call("compute", (("address", Var("inner")),)))),
                    Call("pulse", ()),
                ),
            ),
        ),
    )
    result = hoist_loop_configuration(source, ADAPTER)
    before, after = run(source), run(result.kernel)
    assert before[:2] == after[:2]
    assert before[2]["setup"] == 20 and after[2]["setup"] == 6
    assert before[2]["pulse"] == after[2]["pulse"] == 5
    assert result.report["removed_dynamic_configuration_calls"] == 14
    verify_loop_configuration_rewrite(source, result.kernel, ADAPTER)


def test_same_value_write_with_unknown_order_still_blocks_motion():
    def unordered(call):
        if call.instr == "unordered_same":
            return ConfigurationEffects(writes=(("mode", 7),), ordered=False)
        return project(call)

    adapter = replace(ADAPTER, project=unordered)
    source = CommandSchedule("unordered", (), (Loop("i", 4, (setup(), Call("unordered_same", ()))),))
    assert hoist_loop_configuration(source, adapter).kernel == source


# ---- the hoist_config counterexamples and the prefix the donor's verifier left unchecked ---------


def test_a_setter_in_a_nested_loop_blocks_the_hoist():
    """``hoist_config_misses_nested_setters``: the nested setter runs every iteration too."""
    source = CommandSchedule(
        "nested_setter",
        (),
        (Loop("i", 2, (setup(), Call("compute", ()), Loop("j", 1, (setup(9),)))),),
    )
    result = hoist_loop_configuration(source, ADAPTER)
    assert type(result.kernel.body[0]) is Loop and run(result.kernel) == run(source)
    lifted = replace(source, body=(setup(), replace(source.body[0], body=source.body[0].body[1:])))
    assert run(lifted)[1] != run(source)[1]
    with pytest.raises(ValueError, match="not loop invariant"):
        verify_loop_configuration_rewrite(source, lifted, ADAPTER)


def test_a_setter_after_an_earlier_use_is_not_a_prefix():
    """``hoist_config_moves_past_earlier_uses``: only a leading run of pure setters moves."""
    source = CommandSchedule("earlier_use", (), (setup(9), Loop("i", 1, (Call("compute", ()), setup()))))
    result = hoist_loop_configuration(source, ADAPTER)
    assert result.kernel == source
    lifted = replace(source, body=(setup(9), setup(), replace(source.body[1], body=(Call("compute", ()),))))
    assert run(lifted)[1] != run(source)[1]
    with pytest.raises(ValueError, match="not loop invariant"):
        verify_loop_configuration_rewrite(source, lifted, ADAPTER)


def test_a_moved_prefix_cannot_be_longer_than_the_loop_body():
    """The donor zipped the prefix against the body and never looked at the calls past its end."""
    source = CommandSchedule("short", (), (Loop("i", 3, (setup(),)),))
    padded = replace(source, body=(setup(), Call("reset", ()), replace(source.body[0], body=())))
    assert run(padded)[0] != run(source)[0]
    with pytest.raises(ValueError, match="not loop invariant"):
        verify_loop_configuration_rewrite(source, padded, ADAPTER)


def test_moved_setup_may_not_mention_the_loop_variable_in_any_operand():
    indexed = replace(setup(), sets=(("mode", Var("i")),))
    source = CommandSchedule("indexed", (), (Loop("i", 3, (indexed, Call("compute", ()))),))
    assert hoist_loop_configuration(source, ADAPTER).kernel == source
