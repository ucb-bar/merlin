"""Differential test: the Python loop configuration hoist against its proved Lean model.

Seeded random kernels with loop nests (and some outside the pass's domain) go through the real
``hoist_loop_configuration`` and ``verify_loop_configuration_rewrite`` and through
the compiled ``model.lean``; outputs, report counts and failures (kind and message) must agree
exactly. Digests are not modelled and are not compared.
"""

import random
from collections import Counter
from dataclasses import replace

from merlin.compiler.schedule.commands.ir import NULL, CommandSchedule, CommandScheduleError, Loop, Ptr, Stage, TensorArg, Var, call
from merlin.compiler.target.common.loops.configuration import (
    ConfigurationAdapter,
    ConfigurationEffects,
    ConfigurationUnavailable,
)
from merlin.compiler.target.common.loops.configuration_loops import (
    hoist_loop_configuration,
    verify_loop_configuration_rewrite,
)
from test_configuration_lean import CASES, kernel_json, model  # noqa: F401  (model is a fixture)

SEED = 20261221
REPORT = ("hoisted_static_calls", "removed_dynamic_configuration_calls")


# ---- adapter -----------------------------------------------------------------------------------


def _project(c):
    values = {name: v.value for name, v in c.args if hasattr(v, "value") and type(v.value) is int}
    if c.instr == "setup" and {"field", "value"} <= values.keys():
        return ConfigurationEffects(writes=((f"cfg:{values['field']}", values["value"]),), ordered=True, pure_write=True)
    if c.instr == "setup2" and {"a", "b"} <= values.keys():
        return ConfigurationEffects(writes=(("cfg:0", values["a"]), ("cfg:1", values["b"])), ordered=True, pure_write=True)
    if c.instr == "compute":
        return ConfigurationEffects(reads=(("cfg:0", values.get("mode", 0)),), writes=(("acc", 1),), ordered=True)
    if c.instr == "same" and "value" in values:
        return ConfigurationEffects(writes=(("cfg:0", values["value"]),), ordered=True)
    if c.instr == "reset":
        return ConfigurationEffects(clobbers=("cfg:0",), ordered=True)
    if c.instr == "fence":
        return ConfigurationEffects(ordered=False)
    if c.instr == "load":
        return ConfigurationEffects(ordered=True)
    return None


ADAPTER = ConfigurationAdapter(_project, "differential-test", "differential-test")


# ---- kernels -----------------------------------------------------------------------------------


def _value(rng, bound):
    if bound and rng.random() < 0.08:
        return Var(rng.choice(bound))
    if rng.random() < 0.01:
        return Var("unbound")
    return rng.choice([0, 1, 1, 2])


def _call(rng, bound, tokens):
    kind = rng.choices(
        ["setup", "setup2", "compute", "same", "reset", "fence", "load", "opaque", "async", "pointer"],
        weights=[34, 4, 22, 4, 4, 3, 6, 3, 1, 2],
    )[0]
    if kind == "setup":
        extra = {"sets": {"s": rng.randrange(2)}} if rng.random() < 0.1 else {}
        return call("setup", field=rng.choice([0, 0, 0, 1, 2]), value=_value(rng, bound), **extra)
    if kind == "setup2":
        return call("setup2", a=_value(rng, bound), b=_value(rng, bound))
    if kind == "compute":
        extra = {"alpha": rng.choice([0.5, -2.25])} if rng.random() < 0.1 else {}
        return call("compute", mode=rng.choice([0, 1, 1]), x=Ptr("z" if rng.random() < 0.01 else "x", 0), **extra)
    if kind == "same":
        return call("same", value=rng.choice([1, 2]))
    if kind == "load":
        token = f"t{len(tokens)}" if not bound and rng.random() < 0.3 else None
        if token is not None:
            tokens.append(token)
        stages = (Stage("sp", 0, 4),) if rng.random() < 0.3 else ()
        return call("load", produces=token, stages=stages, y=Ptr("y", 0))
    if kind == "async":
        return call("setup", produces=f"t{len(tokens)}", field=0, value=1)
    if kind == "pointer":
        return call("setup", field=0, value=NULL)
    return call(kind)


def _body(rng, bound, tokens, depth, names):
    out = []
    for _ in range(rng.randrange(1 if depth else 0, 6)):
        if depth < 3 and rng.random() < 0.3:
            var = names.pop(0)
            if rng.random() < 0.01 and bound:
                var = bound[0]
            extent = rng.choice([1, 2, 3, 4]) if rng.random() < 0.98 else 0
            leading = [call("setup", field=0, value=rng.choice([1, 1, 2]))] if rng.random() < 0.6 else []
            out.append(Loop(var, extent, (*leading, *_body(rng, bound + [var], tokens, depth + 1, names))))
        else:
            out.append(_call(rng, bound, tokens))
    return out


def _kernel(rng):
    names = [f"i{n}" for n in range(64)]
    body = _body(rng, [], [], 0, names)
    args = [TensorArg("x", (4,), "i8", "read"), TensorArg("y", (4,), "i32", "write")]
    attrs = ()
    roll = rng.random()
    if roll < 0.1:
        attrs = (("tile", "4"),)
    elif roll < 0.12:
        attrs = (rng.choice([("a, b", "1"), ("k=v", "1"), ("k", "1, 2")]),)
    return CommandSchedule("k", tuple(args), tuple(body), attrs)


def _budgets(rng):
    roll = rng.random()
    if roll < 0.88:
        return 4096, 256, 64
    if roll < 0.96:
        return rng.randrange(1, 16), rng.randrange(1, 5), rng.randrange(1, 4)
    return rng.choice([(0, 256, 64), (4096, 0, 64), (4096, 256, 0), (-3, 256, 64)])


def _lift_any_setup(rng, body):
    """What the old ``hoist_config`` did: move a setup from anywhere in a loop body to before it."""
    out = []
    for s in body:
        if type(s) is Loop:
            setups = [i for i, b in enumerate(s.body) if getattr(b, "instr", None) == "setup"]
            if setups and rng.random() < 0.6:
                i = rng.choice(setups)
                out.append(s.body[i])
                out.append(replace(s, body=_lift_any_setup(rng, s.body[:i] + s.body[i + 1 :])))
                continue
            out.append(replace(s, body=_lift_any_setup(rng, s.body)))
        else:
            out.append(s)
    return tuple(out)


def _mutate(rng, body):
    body = list(body)
    roll = rng.random()
    if roll < 0.25 and body:
        del body[rng.randrange(len(body))]
    elif roll < 0.4 and body:
        body.insert(rng.randrange(len(body) + 1), rng.choice(body))
    elif roll < 0.5 and len(body) > 1:
        i, j = rng.sample(range(len(body)), 2)
        body[i], body[j] = body[j], body[i]
    elif roll < 0.6:
        body.insert(rng.randrange(len(body) + 1), call("setup", field=0, value=rng.choice([1, 2])))
    loops = [i for i, s in enumerate(body) if type(s) is Loop]
    if loops and rng.random() < 0.5:
        i = rng.choice(loops)
        if rng.random() < 0.15:
            body[i] = replace(body[i], extent=body[i].extent + 1)
        else:
            body[i] = replace(body[i], body=_mutate(rng, body[i].body))
    return tuple(body)


def _variant(rng, original, hoisted):
    roll = rng.random()
    if hoisted is not None and roll < 0.35:
        return hoisted
    if roll < 0.6:
        return replace(original, body=_lift_any_setup(rng, original.body))
    if roll < 0.63:
        return replace(original, name="other")
    base = hoisted if hoisted is not None and rng.random() < 0.5 else original
    return replace(base, body=_mutate(rng, base.body))


# ---- outcomes ----------------------------------------------------------------------------------


def _outcome(fn):
    try:
        return {"ok": fn()}
    except ConfigurationUnavailable as exc:
        return {"error": {"kind": "unavailable", "message": str(exc)}}
    except CommandScheduleError as exc:
        return {"error": {"kind": "kernel", "message": str(exc)}}
    except ValueError as exc:
        return {"error": {"kind": "value", "message": str(exc)}}


def _hoist(k, enabled, budgets):
    calls, fields, depth = budgets

    def run():
        result = hoist_loop_configuration(
            k, ADAPTER, enabled=enabled, max_calls=calls, max_fields=fields, max_depth=depth
        )
        return {
            "kernel": kernel_json.kernel(result.kernel),
            "report": {**{key: result.report[key] for key in REPORT}, "enabled": enabled},
        }

    return _outcome(run)


def _verify(k, modified, budgets):
    calls, fields, depth = budgets
    return _outcome(
        lambda: {
            "report": {
                key: value
                for key, value in verify_loop_configuration_rewrite(
                    k, modified, ADAPTER, max_calls=calls, max_fields=fields, max_depth=depth
                ).items()
                if key in REPORT
            }
        }
    )


def _case(k, budgets, *, modified=None, enabled=None):
    calls, fields, depth = budgets
    case = {
        "kernel": kernel_json.kernel(k),
        "adapter": kernel_json.adapter(_project, k, *(() if modified is None else (modified,))),
        "max_calls": calls,
        "max_fields": fields,
        "max_depth": depth,
    }
    if modified is not None:
        case["modified"] = kernel_json.kernel(modified)
    if enabled is not None:
        case["enabled"] = enabled
    return case


def _label(outcome):
    if "error" in outcome:
        return outcome["error"]["kind"]
    return "ok-hoisted" if outcome["ok"]["report"]["hoisted_static_calls"] else "ok"


def _compare(pass_name, cases, expected, model, tmp_path):  # noqa: F811
    actual = model(pass_name, cases, tmp_path)
    assert len(actual) == len(expected)
    mismatches = [(i, cases[i], expected[i], actual[i]) for i in range(len(cases)) if expected[i] != actual[i]]
    assert not mismatches, mismatches[:2]
    return Counter(_label(o) for o in expected)


def test_hoist_matches_the_lean_model(model, tmp_path):  # noqa: F811
    rng = random.Random(SEED)
    cases, expected = [], []
    for _ in range(CASES):
        k, enabled, budgets = _kernel(rng), rng.random() < 0.9, _budgets(rng)
        cases.append(_case(k, budgets, enabled=enabled))
        expected.append(_hoist(k, enabled, budgets))
    labels = _compare("hoist_loop_configuration", cases, expected, model, tmp_path)
    assert labels["ok-hoisted"] >= CASES // 10 and labels["ok"] >= CASES // 10, labels
    assert labels["value"] and labels["unavailable"] and labels["kernel"], labels


def test_verify_matches_the_lean_model(model, tmp_path):  # noqa: F811
    rng = random.Random(SEED + 1)
    cases, expected = [], []
    for _ in range(CASES):
        k, budgets = _kernel(rng), _budgets(rng)
        result = _hoist(k, True, budgets)
        hoisted = None
        if "ok" in result:
            calls, fields, depth = budgets
            hoisted = hoist_loop_configuration(
                k, ADAPTER, max_calls=calls, max_fields=fields, max_depth=depth
            ).kernel
        modified = _variant(rng, k, hoisted)
        cases.append(_case(k, budgets, modified=modified))
        expected.append(_verify(k, modified, budgets))
    labels = _compare("verify_loop_configuration_rewrite", cases, expected, model, tmp_path)
    assert labels["ok-hoisted"] >= CASES // 20 and labels["value"] >= CASES // 5, labels


def test_model_reports_a_hoist(model, tmp_path):  # noqa: F811
    """The comparison is not vacuous: the model hoists, and counts what it saved."""
    k = CommandSchedule("k", (), (Loop("i", 4, (call("setup", field=0, value=1), call("compute", mode=1))),), ())
    [out] = model("hoist_loop_configuration", [_case(k, (4096, 256, 64), enabled=True)], tmp_path)
    assert out["ok"]["report"]["hoisted_static_calls"] == 1
    assert out["ok"]["report"]["removed_dynamic_configuration_calls"] == 3
    assert "call" in out["ok"]["kernel"]["body"][0]
