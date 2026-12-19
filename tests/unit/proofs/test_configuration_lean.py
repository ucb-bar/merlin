"""Differential test: the Python configuration pass against its proved Lean model.

Seeded random straight-line kernels (and some outside the pass's domain) go through the real
``eliminate_redundant_configuration``, ``verify_configuration_rewrite`` and
``verify_configuration_state`` and through ``lake exe merlinlib-model``; outputs, reports and
failures (kind and message) must agree exactly. Digests are not modelled and are not compared.
"""

import importlib.util
import json
import os
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from merlin.compiler.schedule.kernel_ir.ir import NULL, Const, Kernel, KernelError, Ptr, Stage, TensorArg, Var, call, loop
from merlin.compiler.target.common.loops.configuration import (
    ConfigurationAdapter,
    ConfigurationEffects,
    ConfigurationUnavailable,
    eliminate_redundant_configuration,
    verify_configuration_rewrite,
    verify_configuration_state,
)

ROOT = Path(__file__).resolve().parents[3]
PROOFS = ROOT / "lib" / "proofs"
CASES = 1000
SEED = 20261219


def _lake():
    found = shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake")
    return found if Path(found).exists() else None


def _json_module():
    spec = importlib.util.spec_from_file_location("kernel_json", PROOFS / "py" / "kernel_json.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kernel_json = _json_module()


@pytest.fixture(scope="module")
def model():
    lake = _lake()
    if lake is None:
        pytest.skip("lake is unavailable; install elan with leanprover/lean4:v4.37.1 to run the Lean model")
    subprocess.run([lake, "build", "merlinlib-model"], cwd=PROOFS, check=True, capture_output=True, text=True)
    exe = PROOFS / ".lake" / "build" / "bin" / "merlinlib-model"

    def run(pass_name, cases, workdir):
        path = workdir / f"{pass_name}.json"
        path.write_text(json.dumps({"cases": cases}))
        out = subprocess.run([str(exe), pass_name, str(path)], check=True, capture_output=True, text=True)
        return json.loads(out.stdout)

    return run


# ---- adapter -----------------------------------------------------------------------------------
# Effects decoded from actual integer operands, in the style of the selected-contract adapter.


def _project(c):
    values = {name: v.value for name, v in c.args if type(v) is Const}
    if c.instr == "config" and {"field", "value"} <= values.keys():
        if not 0 <= values["field"] < 3:
            return None
        return ConfigurationEffects(writes=((f"cfg:{values['field']}", values["value"]),), ordered=True, pure_write=True)
    if c.instr == "config2" and {"a", "b"} <= values.keys():
        return ConfigurationEffects(writes=(("cfg:0", values["a"]), ("cfg:1", values["b"])), ordered=True, pure_write=True)
    if c.instr == "compute" and "mode" in values:
        return ConfigurationEffects(reads=(("cfg:0", values["mode"]),), writes=(("acc:0", 1),), ordered=True)
    if c.instr == "mix" and "mode" in values:
        return ConfigurationEffects(
            reads=(("cfg:1", values["mode"]), ("cfg:0", 0)), writes=(("cfg:2", values["mode"]),), ordered=True
        )
    if c.instr == "reset":
        return ConfigurationEffects(clobbers=("cfg:0", "cfg:1"), ordered=True)
    if c.instr == "fence" and "mode" in values:
        return ConfigurationEffects(reads=(("cfg:1", values["mode"]),), ordered=False)
    if c.instr == "load":
        return ConfigurationEffects(ordered=True)
    return None


ADAPTER = ConfigurationAdapter(_project, "differential-test", "differential-test")


# ---- kernels -----------------------------------------------------------------------------------


def _offset(rng):
    return Var("i") if rng.random() < 0.02 else rng.randrange(4)


def _call(rng, tokens, state):
    """One call; values mostly follow ``state``, the configuration the kernel intends."""
    kind = rng.choices(
        ["config", "config2", "compute", "mix", "reset", "fence", "load", "opaque", "async"],
        weights=[30, 6, 16, 4, 3, 3, 6, 3, 1],
    )[0]

    def value(key):
        return state[key] if key in state and rng.random() < 0.8 else rng.randrange(3)

    if kind == "config":
        key = rng.choice([0, 0, 0, 1, 1, 2, 3])
        v = value(key)
        state[key] = v
        return call("config", field=key, value=v)
    if kind == "config2":
        a, b = value(0), value(1)
        state.update({0: a, 1: b})
        return call("config2", a=a, b=b)
    if kind == "compute":
        extra = {"alpha": rng.choice([0.5, 1.0, -2.25])} if rng.random() < 0.2 else {}
        awaits = (rng.choice(tokens),) if tokens and rng.random() < 0.3 else ()
        if rng.random() < 0.01:
            awaits = ("missing",)
        tensor = "z" if rng.random() < 0.01 else "x"
        return call("compute", awaits=awaits, x=Ptr(tensor, _offset(rng)), mode=value(0), **extra)
    if kind == "mix":
        mode = value(1)
        state[2] = mode
        return call("mix", mode=mode, out=NULL)
    if kind == "reset":
        state.pop(0, None)
        state.pop(1, None)
        return call("reset")
    if kind == "fence":
        mode = value(1)
        state.clear()
        return call("fence", mode=mode)
    if kind == "load":
        token = f"t{len(tokens)}" if rng.random() < 0.5 else None
        if token is not None and rng.random() < 0.05 and tokens:
            token = tokens[0]
        stages = (Stage("sp", 0, 4),) if rng.random() < 0.3 else ()
        if token is not None:
            tokens.append(token)
        return call("load", produces=token, stages=stages, y=Ptr("y", _offset(rng)))
    if kind == "async":
        return call("config", produces=f"t{len(tokens)}", awaits=(), field=0, value=value(0))
    state.clear()
    return call("opaque", n=rng.randrange(3))


def _kernel(rng):
    tokens, state = [], {}
    body = [_call(rng, tokens, state) for _ in range(rng.randrange(13))]
    if body and rng.random() < 0.04:
        at = rng.randrange(len(body))
        body[at : at + 2] = [loop("j", rng.choice([0, 2]), *body[at : at + 2])]
    args = [TensorArg("x", (4,), "i8", "read"), TensorArg("y", (4,), "i32", "write")]
    if rng.random() < 0.01:
        args.append(TensorArg("x", (4,), "i8", "read"))
    if rng.random() < 0.01:
        args[0] = TensorArg("x", (4,), "u3", "read")
    attrs = ()
    roll = rng.random()
    if roll < 0.1:
        attrs = (("tile", "4"),)
    elif roll < 0.13:
        attrs = (rng.choice([("a, b", "1"), ("k=v", "1"), ("k", "1, 2")]),)
    return Kernel("k", tuple(args), tuple(body), attrs)


def _budgets(rng):
    roll = rng.random()
    if roll < 0.9:
        return 4096, 256
    if roll < 0.95:
        return rng.randrange(1, 13), rng.randrange(1, 6)
    return rng.choice([(0, 256), (4096, 0), (4096, -1), (-3, 256)])


def _variant(rng, original, eliminated):
    if eliminated is not None and rng.random() < 0.4:
        return eliminated
    body = list(original.body)
    roll = rng.random()
    if roll < 0.35 and body:
        body = [s for s in body if rng.random() < 0.7]
    elif roll < 0.5 and body:
        body.insert(rng.randrange(len(body) + 1), rng.choice(body))
    elif roll < 0.6 and len(body) > 1:
        i, j = rng.sample(range(len(body)), 2)
        body[i], body[j] = body[j], body[i]
    elif roll < 0.65:
        return Kernel("other", original.args, original.body, original.attrs)
    elif roll < 0.7:
        body.append(call("config", field=0, value=rng.randrange(3)))
    return Kernel(original.name, original.args, tuple(body), original.attrs)


# ---- outcomes ----------------------------------------------------------------------------------


def _report(report, keys):
    return {key: report[key] for key in keys}


REWRITE = ("source_calls", "actual_calls", "removed_calls", "barriers")


def _outcome(fn):
    try:
        return {"ok": fn()}
    except ConfigurationUnavailable as exc:
        return {"error": {"kind": "unavailable", "message": str(exc)}}
    except KernelError as exc:
        return {"error": {"kind": "kernel", "message": str(exc)}}
    except ValueError as exc:
        return {"error": {"kind": "value", "message": str(exc)}}


def _eliminate(k, enabled, calls, fields):
    def run():
        result = eliminate_redundant_configuration(k, ADAPTER, enabled=enabled, max_calls=calls, max_fields=fields)
        return {
            "kernel": kernel_json.kernel(result.kernel),
            "report": _report(result.report, (*REWRITE, "enabled")),
        }

    return _outcome(run)


def _verify(k, modified, calls, fields):
    return _outcome(
        lambda: {
            "report": _report(
                verify_configuration_rewrite(k, modified, ADAPTER, max_calls=calls, max_fields=fields), REWRITE
            )
        }
    )


def _state(k, calls, fields):
    def run():
        report = verify_configuration_state(k, ADAPTER, max_calls=calls, max_fields=fields)
        return {
            "report": {
                "checked_reads": report["checked_reads"],
                "known_final_state": [list(p) for p in report["known_final_state"].items()],
            }
        }

    return _outcome(run)


def _case(k, calls, fields, *, modified=None, enabled=None):
    case = {
        "kernel": kernel_json.kernel(k),
        "adapter": kernel_json.adapter(_project, k, *(() if modified is None else (modified,))),
        "max_calls": calls,
        "max_fields": fields,
    }
    if modified is not None:
        case["modified"] = kernel_json.kernel(modified)
    if enabled is not None:
        case["enabled"] = enabled
    return case


def _label(outcome):
    if "error" in outcome:
        return outcome["error"]["kind"]
    report = outcome["ok"]["report"]
    return "ok-removed" if report.get("removed_calls") else "ok"


def _compare(pass_name, cases, expected, model, tmp_path):
    actual = model(pass_name, cases, tmp_path)
    assert len(actual) == len(expected)
    mismatches = [
        (i, cases[i], expected[i], actual[i]) for i in range(len(cases)) if expected[i] != actual[i]
    ]
    assert not mismatches, json.dumps(mismatches[:3], indent=1)
    return Counter(_label(o) for o in expected)


def test_eliminate_matches_the_lean_model(model, tmp_path):
    rng = random.Random(SEED)
    cases, expected = [], []
    for _ in range(CASES):
        k, enabled = _kernel(rng), rng.random() < 0.9
        calls, fields = _budgets(rng)
        cases.append(_case(k, calls, fields, enabled=enabled))
        expected.append(_eliminate(k, enabled, calls, fields))
    labels = _compare("eliminate_redundant_configuration", cases, expected, model, tmp_path)
    assert labels["ok-removed"] >= CASES // 10 and labels["ok"] >= CASES // 10, labels
    assert labels["value"] and labels["unavailable"] and labels["kernel"], labels


def test_verify_matches_the_lean_model(model, tmp_path):
    rng = random.Random(SEED + 1)
    cases, expected = [], []
    for _ in range(CASES):
        k = _kernel(rng)
        calls, fields = _budgets(rng)
        result = _eliminate(k, True, calls, fields)
        eliminated = None
        if "ok" in result:
            eliminated = eliminate_redundant_configuration(
                k, ADAPTER, max_calls=calls, max_fields=fields
            ).kernel
        modified = _variant(rng, k, eliminated)
        cases.append(_case(k, calls, fields, modified=modified))
        expected.append(_verify(k, modified, calls, fields))
    labels = _compare("verify_configuration_rewrite", cases, expected, model, tmp_path)
    assert labels["ok-removed"] >= CASES // 20 and labels["value"] >= CASES // 10, labels


def test_state_matches_the_lean_model(model, tmp_path):
    rng = random.Random(SEED + 2)
    cases, expected = [], []
    for _ in range(CASES):
        k = _kernel(rng)
        calls, fields = _budgets(rng)
        cases.append(_case(k, calls, fields))
        expected.append(_state(k, calls, fields))
    labels = _compare("verify_configuration_state", cases, expected, model, tmp_path)
    assert labels["ok"] >= CASES // 10 and labels["unavailable"] >= CASES // 10, labels


def test_model_reports_a_disagreement(model, tmp_path):
    """The comparison is not vacuous: a wrong expectation is caught."""
    k = Kernel("k", (), (call("config", field=0, value=1), call("config", field=0, value=1)), ())
    case = _case(k, 4096, 256, enabled=True)
    [out] = model("eliminate_redundant_configuration", [case], tmp_path)
    assert out["ok"]["report"]["removed_calls"] == 1
    assert len(out["ok"]["kernel"]["body"]) == 1
