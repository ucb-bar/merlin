"""Score a frozen cohort of complete invocations against deployed and float references.

Metric definitions follow Merlin e7df771e8, src/merlin/model_check/metrics.py
and numerics_report.py, Apache-2.0, UC Berkeley Architecture Research.
"""

import hashlib
import io
import json
import math

import numpy as np


def _pinned(root, pin):
    raw = (root / pin["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError(f"array digest differs for {pin['path']}")
    return raw


def _load(root, pin):
    with np.load(io.BytesIO(_pinned(root, pin)), allow_pickle=False) as arrays:
        return dict(arrays)


def _logsoftmax(values):
    shifted = values - np.max(values, axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _metrics(policy, values, references, tokens):
    for a, b in zip(values, references, strict=True):
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("incompatible or nonfinite judged output")
    kind = policy["kind"]
    if kind == "per_channel":
        a, b = values[-1], references[-1]
        axis = policy["channel_axis"]
        errors = []
        for c in range(policy["channels"]["first"], policy["channels"]["last"] + 1):
            u, v = a.take(c, axis=axis), b.take(c, axis=axis)
            errors.append(
                float(np.linalg.norm(u - v)) / (float(np.linalg.norm(v)) or 1.0)
            )
        return {"rel_rmse_worst": max(errors)}
    a, b = (
        np.concatenate([x.reshape(-1, x.shape[-1]) for x in rows])
        for rows in (values, references)
    )
    top = np.argmax(b, axis=-1)
    result = {"top1_agree": float(np.mean(top == np.argmax(a, axis=-1)))}
    if kind == "logits":
        norm = float(np.linalg.norm(a) * np.linalg.norm(b))
        if not norm:
            raise ValueError("cosine is undefined for a zero logit vector")
        result["cosine"] = float(np.sum(a * b) / norm)
        for k in policy.get("topk", []):
            topk = np.argsort(-a, axis=-1, kind="stable")[:, :k]
            result[f"top{k}_agree"] = float(np.any(topk == top[:, None], axis=1).mean())
    elif kind == "next_token_distribution":
        logp, logq = _logsoftmax(b), _logsoftmax(a)
        result["kl_mean"] = float(
            np.mean(np.sum(np.exp(logp) * (logp - logq), axis=-1))
        )
        if "perplexity" in policy.get("reporting", {}):
            if (
                tokens is None
                or tokens.shape != (len(values) - 1,)
                or tokens.dtype.kind not in "iu"
                or np.any(tokens < 0)
                or np.any(tokens >= a.shape[-1])
                or len(a) != len(values)
            ):
                raise ValueError(
                    "requires one continuation target per scored distribution"
                )
            result["perplexity"] = math.exp(
                -float(logq[np.arange(len(tokens)), tokens].mean())
            )
    else:
        raise ValueError(f"unknown output kind {kind!r}")
    return result


def _aggregate(values, method):
    functions = {"mean": np.mean, "max": np.max, "min": np.min,
                 "p90": lambda samples: np.percentile(samples, 90)}
    return float(functions[method](values))


def score_reference_metrics(policy, samples):
    """Apply absolute application quality thresholds to paired model outputs."""
    rules = policy["admission"]
    if not samples or not rules:
        raise ValueError("reference qualification needs samples and quality thresholds")
    checks = []
    for rule in rules:
        thresholds = set(rule) & {"min", "max"}
        if len(thresholds) != 1 or {"max_ratio_to_baseline", "max_regression"} & rule.keys():
            raise ValueError("reference qualification needs an absolute quality threshold")
        threshold, = thresholds
        value = _aggregate([sample[rule["metric"]] for sample in samples], rule.get("aggregate", "mean"))
        ok = value >= rule["min"] if threshold == "min" else value <= rule["max"]
        checks.append({**rule, "value": value, "pass": bool(ok)})
    return checks


def compare_layer(actual, expected, policy, layer):
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or actual.dtype.kind not in "fiub"
    ):
        return False
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        return False
    overrides = policy.get("layers", {}).get(layer, {})
    atol = overrides.get("atol", policy.get("default_layer_atol", 0))
    rtol = overrides.get("rtol", policy.get("default_layer_rtol", 0))
    if expected.dtype.kind != "f" or not (atol or rtol):
        return actual.tobytes() == expected.tobytes()
    return bool(
        np.allclose(
            actual.astype(np.float64), expected.astype(np.float64), atol=atol, rtol=rtol
        )
    )


def _continuation(root, row, steps):
    corpus = _load(root, row["input_file"])["tokens"]
    prompt = _load(root, row["prefill_input"])["tokens"]
    if prompt.ndim == 2 and prompt.shape[0] == 1:
        prompt = prompt[0]
    if (
        corpus.ndim != 1
        or prompt.ndim != 1
        or not prompt.size
        or prompt.dtype.kind not in "iu"
        or corpus.dtype.kind not in "iu"
        or prompt.size + steps > corpus.size
        or not np.array_equal(prompt, corpus[: prompt.size])
    ):
        raise ValueError("prefill tokens differ from the frozen evaluation prefix")
    tokens = corpus[prompt.size : prompt.size + steps]
    if "continuation" in row:
        supplied = _load(root, row["continuation"])["tokens"]
        if supplied.dtype.kind not in "iu" or not np.array_equal(tokens, supplied):
            raise ValueError("continuation differs from the frozen evaluation input")
    return tokens


def score(design, workload_id, manifest):
    selection = json.loads(manifest.read_text())
    workload = next(
        (w for w in design.application["workloads"] if w["id"] == workload_id), None
    )
    if (
        workload is None
        or selection.get("design_sha256") != design.sha256
        or selection.get("workload") != workload_id
    ):
        raise ValueError("selection does not match the workload and design")
    from merlin.contracts.applications import require_model_quality
    from merlin.verification.reference import storage_dtype

    require_model_quality(workload)

    bundle = json.loads(_pinned(manifest.parent, selection["capture_manifest"]))
    captured_phases = [
        workload.get("capture_phases", {}).get(phase, phase)
        for phase in workload["phases"]
    ]
    if (
        bundle.get("schema") != "m2m.bundle"
        or bundle["workload"]["name"] != workload.get("capture")
        or [p["name"] for p in bundle["programs"]] != captured_phases
    ):
        raise ValueError("capture interface differs from the application")
    interfaces = {
        phase: {
            r["key"]: (tuple(r["shape"]), np.dtype(storage_dtype(r["dtype"])))
            for r in program["results"]
        }
        for phase, program in zip(workload["phases"], bundle["programs"], strict=True)
    }
    pin = selection["evaluation_manifest"]
    if pin["sha256"] != workload["dataset"].get("manifest_sha256"):
        raise ValueError("evaluation roster does not match the design")
    dataset = json.loads(_pinned(manifest.parent, pin))["models"][workload_id]
    split = selection["split"]
    members = {
        item["id"]: item for item in dataset["selection"] if item["split"] == split
    }
    if not members:
        raise ValueError("empty evaluation split")
    draws = workload["quality"].get("reference", {}).get("seeds", {}).get("count", 1)
    cohort = []
    samples = selection["samples"]
    for member in members:
        selected = [key for key, sample in samples.items() if sample["input"] == member]
        if (
            len(selected) != draws
            or draws > 1
            and len({samples[key]["noise_seed"] for key in selected}) != draws
        ):
            raise ValueError(
                f"incomplete evaluation or duplicate noise draws for {member}"
            )
        for key in selected:
            pin = samples[key]["input_file"]
            matching = [
                h
                for path, h in dataset["derived"].items()
                if path.startswith(f"{split}/{member}/")
            ]
            if pin["sha256"] not in matching:
                raise ValueError(
                    "sample input differs from the frozen evaluation input"
                )
            _pinned(manifest.parent, pin)
        cohort.extend(selected)
    if set(cohort) != set(samples):
        raise ValueError("unexpected sample outside the cohort")
    policy = workload["quality"]
    phases = [
        phase
        for phase in workload["phases"]
        for _ in range(workload.get("repeats", {}).get(phase, 1))
    ]
    reports = []
    for sample in cohort:
        row = samples[sample]
        if [inv["phase"] for inv in row["invocations"]] != phases:
            raise ValueError("invocations differ from the complete workload schedule")
        judged = {role: [] for role in ("actual", "fp32", "baseline")}
        functional = []
        layer_checks = []
        regression = design.numerics.get("regression", {})
        for inv in row["invocations"]:
            actual, expected = (
                _load(manifest.parent, inv[key]) for key in ("actual", "deployed")
            )
            signatures = {
                key: (value.shape, value.dtype) for key, value in expected.items()
            }
            if (
                not expected
                or set(actual) != set(expected)
                or signatures != interfaces[inv["phase"]]
            ):
                raise ValueError("all deployed output arrays are required")
            for key, ref in expected.items():
                a = actual[key]
                exact = (
                    a.dtype == ref.dtype
                    and a.shape == ref.shape
                    and np.isfinite(ref).all()
                    and a.tobytes() == ref.tobytes()
                )
                functional.append(
                    {"phase": inv["phase"], "output": key, "exact": bool(exact)}
                )
            observations = inv.get("layers", {})
            for name in workload.get("observed_layers", {}).get(inv["phase"], []):
                if name not in observations:
                    raise ValueError(f"missing required observation of layer {name!r}")
            for name, pins in observations.items():
                a, b = (
                    _load(manifest.parent, pins[role])
                    for role in ("actual", "deployed")
                )
                if not b or a.keys() != b.keys():
                    raise ValueError("incomplete layer outputs")
                layer_checks.append(
                    {
                        "layer": name,
                        "pass": all(
                            compare_layer(a[k], b[k], regression, name) for k in b
                        ),
                    }
                )
            for output in policy["outputs"]:
                if inv["phase"] != output["program"]:
                    continue
                key = "out" + str(output["output"])
                for role in judged:
                    value = (
                        actual
                        if role == "actual"
                        else _load(manifest.parent, inv[role])
                    )[key]
                    if policy["kind"] == "next_token_distribution":
                        value = value.reshape(-1, value.shape[-1])[-1:]
                    judged[role].append(value.astype(np.float64))
        tokens = (
            _continuation(manifest.parent, row, len(judged["actual"]) - 1)
            if "perplexity" in policy.get("reporting", {})
            else None
        )
        reports.append(
            {
                "sample": sample,
                "functional": functional,
                "layers": layer_checks,
                **{
                    role: _metrics(policy, judged[role], judged["fp32"], tokens)
                    for role in ("actual", "baseline")
                },
            }
        )
    checks = []
    rules = list(policy["admission"])
    ppl = policy.get("reporting", {}).get("perplexity", {})
    if (
        ppl
        and ppl.get("threshold") != "report_only"
        and not any(r["metric"] == "perplexity" for r in rules)
    ):
        rule = {"metric": "perplexity", "aggregate": "mean"}
        if isinstance(ppl.get("threshold"), (int, float)):
            rule["max"] = ppl["threshold"]
        rules.append(rule)
    for rule in rules:
        metric, agg = rule["metric"], rule.get("aggregate", "mean")
        value, base = (
            _aggregate([row[role][metric] for row in reports], agg)
            for role in ("actual", "baseline")
        )
        if "max_ratio_to_baseline" in rule:
            ok = value <= base * rule["max_ratio_to_baseline"]
        elif "min" in rule:
            ok = value >= rule["min"]
        elif "max" in rule:
            ok = value <= rule["max"]
        else:
            allowance = rule.get(
                "max_regression", regression.get("default_quality_regression", 0)
            )
            ok = (
                value >= base - allowance
                if metric in {"cosine", "top1_agree", "top5_agree"}
                else value <= base + allowance
            )
        checks.append({**rule, "value": value, "baseline": base, "pass": bool(ok)})
    success = all(c["exact"] for r in reports for c in r["functional"]) and all(
        c["pass"] or c.get("report_only") for c in checks
    )
    success = success and all(c["pass"] for r in reports for c in r["layers"])
    return {
        "ok": bool(success),
        "design_sha256": design.sha256,
        "workload": workload_id,
        "cohort": cohort,
        "samples": reports,
        "quality": checks,
    }
