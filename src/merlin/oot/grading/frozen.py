"""Stage and replay self-checking executables from one promoted compiler on FireSim."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from merlin.common.digest import canonical_sha256, is_sha256, sha256_file
from merlin.oot.engines import MARKER, Job, Outcome, engine
from merlin.oot.engines.drivers.firesim import interpret, reported, same, slot_program, uploads_from
from merlin.oot.grading import measurement as m
from merlin.oot.repository import versions


def _verified_replays(stage, verdict):
    return m.verify_replays(stage, verdict)


def _promotion(run):
    record = m.read(run / "stages.json")
    final = record.get("final") or {}
    if record.get("status") != "done" or record.get("final_error") or final.get("passed") is not True:
        raise ValueError("require a finished study with a passing independent numerical grade")
    promoted = [s for s in record["stages"] if s.get("commit") and s["status"] in ("done", "fallback")]
    commit = final["commit"]
    if (not promoted or promoted[-1]["commit"] != commit or promoted[-1]["name"] != final["stage"]
            or record["incumbent"]["commit"] != commit
            or versions.head(run / "oot.git", "refs/tags/" + final["stage"] + "^{commit}") != commit):
        raise ValueError("the final grade and promoted compiler tag disagree")
    verdict = m.read(run / "final" / f"{commit}.json")
    if verdict != final["verdict"] or verdict["passed"] is not True or verdict.get("error"):
        raise ValueError("inconsistent independent grade")
    checks = verdict["checks"]
    tiers = [c["name"].partition("/")[0] for c in checks]
    evaluation = record.get("evaluation", {})
    if "tiers" in evaluation and final["tiers"] != evaluation["tiers"]:
        raise ValueError("independent grade differs from the pre-authoring tier list")
    deferred = evaluation.get("session_mode") == "fpga"
    expected = [name for name in final["tiers"] if not (deferred and name == "session-link")]
    if (not checks or final["checks"] != f"{len(checks)}/{len(checks)}"
            or list(dict.fromkeys(tiers)) != expected or set(final["tiers"]) != set(verdict["metrics_by_tier"])):
        raise ValueError("independent grade does not cover its declared tiers")
    if deferred != ("session-link" in final["tiers"]) or final.get("pending_fpga", []) != (
        ["model-session"] if deferred else []
    ):
        raise ValueError("missing or unexpected pending FPGA session")
    _verified_replays(promoted[-1], verdict)
    if "session_mode" in evaluation:
        key = "session-link" if deferred else "model-session"
        receipt = verdict["metrics_by_tier"].get(key, {}).get("session", {})
        if (not is_sha256(evaluation.get("session_input_sha256"))
                or receipt.get("input_sha256") != evaluation["session_input_sha256"]):
            raise ValueError("session differs from the pre-authoring evaluator input")
    with TemporaryDirectory(prefix="merlin-promoted-") as tmp:
        versions.extract(run / "oot.git", commit, Path(tmp))
        # Native compilers expose ./compile and have no generated OOT manifest.
        target = evaluation.get("native_target")
        if target:
            if not (Path(tmp) / "compile").is_file() or not os.access(Path(tmp) / "compile", os.X_OK):
                raise ValueError("native promotion lacks an executable compile entry point")
        else:
            target = m.read(Path(tmp) / "merlin-oot.json")["target"]
        return commit, target, m.compiler_identity(Path(tmp)), verdict


def _verify_design(run, design):
    """Accept the run's original platform declaration or a complete source snapshot."""
    record = m.read(run / "stages.json")
    if "design_identity" in record:
        if record["design_identity"] != m.design_identity(design / "spec"):
            raise ValueError("design or FPGA declaration differs from the frozen run")
        return
    # Archived studies predate per-run pins. Their evaluator recorded file
    # digests before authoring, in the source tree that contains the run.
    snapshot = next((p for p in run.resolve().parents if (p / "files.sha256").is_file()), None)
    if snapshot is None or not design.resolve().is_relative_to(snapshot):
        raise ValueError("missing frozen design identity or original snapshot")
    prefix = design.resolve().relative_to(snapshot).as_posix() + "/"
    pins = {}
    for line in (snapshot / "files.sha256").read_text().splitlines():
        digest, _, path = line.partition("  ")
        path = path.removeprefix("./")
        if path.startswith(prefix + "spec/") or path == prefix + "sims/fpga-sim.json":
            if path in pins:
                raise ValueError("duplicate design path in the source snapshot")
            pins[path] = digest
    files = [p for p in (design / "spec").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files.append(design / "sims" / "fpga-sim.json")
    if len(files) < 2 or {prefix + p.relative_to(design).as_posix(): sha256_file(p) for p in files} != pins:
        raise ValueError("design or FPGA declaration differs from the source snapshot")


def _checked_elf(path, root, digest):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not is_sha256(digest) or sha256_file(path) != digest:
        raise ValueError(f"invalid frozen ELF or digest at {path}")
    return path


def _session(path, row, metrics, tree, case):
    from merlin.oot.grading.session import SCHEMA

    session = metrics["session"]
    spec = session["declaration"]
    if (session["compiler_sha256"] != tree or session["elf_sha256"] != row["elf_sha256"]
            or spec["schema"] != SCHEMA or spec["name"] != case
            or not all(is_sha256(spec[key]) for key in ("bundle_sha256", "oracle_sha256"))
            or sha256_file(path.with_name("session.c")) != session["harness_sha256"]
            or len(session["phase_sha256"]) != len(spec["repeats"]) or not spec["repeats"]
            or not all(is_sha256(digest) for digest in session["phase_sha256"])
            or row["protocol"] != m.FIRST_PROTOCOL):
        raise ValueError("linked session is not bound to the promoted compiler and reference")
    row["session"] = session


def _independent(run, verdict, tree):
    links = [a for a in verdict["artifacts"] if a.get("kind") == "session-link"]
    artifacts = [a for a in verdict["artifacts"] if a["path"].endswith(".elf") and a not in links]
    for check, artifact in zip(verdict["checks"], artifacts, strict=True):
        tier, _, case = check["name"].partition("/")
        if not case or check["passed"] is not True or artifact.get("pruned"):
            raise ValueError("incomplete qualification case")
        if artifact["run"] != f"fpga-run-elf {artifact['path']} {case}":
            raise ValueError(f"unmatched executable for {check['name']}")
        metrics = verdict["metrics_by_tier"][tier]
        path = _checked_elf(artifact["path"], run / "final", artifact["sha256"])
        row = dict(name=check["name"], tier=tier, elf_sha256=artifact["sha256"],
                   protocol=metrics.get("invocation_protocol"), model_cycles=metrics.get("cycles_by_program", {}).get(case))
        if tier.startswith("replay-"):
            row["workload_sha256"] = metrics["workload_sha256"]
        if tier.startswith("replay-") or metrics.get("engine") == "spike-timing":
            report = Path(metrics["profile_by_program"][case]["report"])
            _checked_window(path, artifact["sha256"], row["model_cycles"], report, metrics["engine_build"])
        if tier == "model-session":
            if metrics["engine_build"].get("pinned") is not True or metrics["fidelity"] != "cycle-approx":
                raise ValueError("unqualified session simulator")
            _session(path, row, metrics, tree, case)
        yield path, row
    if links or "session-link" in verdict["metrics_by_tier"]:
        metrics = verdict["metrics_by_tier"].get("session-link", {})
        if (len(links) != 1 or links[0].get("pruned") or not links[0]["path"].endswith(".elf")
                or set(metrics) != {"session", "evaluation", "invocation_protocol"}
                or metrics["evaluation"] != "pending_fpga" or "model-session" in verdict["metrics_by_tier"]):
            raise ValueError("require exactly one pending session ELF without numerical credit")
        link, = links
        path = _checked_elf(link["path"], run / "final", link["sha256"])
        case = metrics["session"]["declaration"]["name"]
        row = dict(name=f"model-session/{case}", tier="model-session", elf_sha256=link["sha256"],
                   protocol=metrics["invocation_protocol"], model_cycles=None, simulation="not_run")
        _session(path, row, metrics, tree, case)
        yield path, row


def _checked_window(path, digest, cycles, report, engine_build):
    """Check execution separately from cycle support, including for untimed controls."""
    report = report.resolve(strict=True)
    if report.parent != path.parent:
        raise ValueError("replay evidence is outside the ELF directory")
    timing = m.read(report)
    scope = m.counter_scope(timing)
    timed = cycles is not None
    if (engine_build["pinned"] is not True
            or timing.get("model_sha256") != engine_build["sha256"]["model"]
            or timing.get("feature_engine_sha256") != engine_build["build"]["feature_engine_sha256"]
            or timing.get("execution_completed") is not True or timing.get("functional_status") != "PASS"
            or timing.get("raw_functional_exit_code") != 0
            or timing.get("elf_sha256") != digest or scope.get("elf_sha256") != digest
            or timing.get("timing_complete") is not timed
            or timing.get("estimated_cycles") != cycles or (timed and not m.genuine_cycles(cycles))):
        raise ValueError(f"invalid simulator evidence for {path}")
    return scope


def _replay_elf(receipt, root, engine_build):
    outcome = receipt["outcome"]
    path = _checked_elf(outcome["elf"], root, outcome["sha256"])
    report = Path(outcome["profile"]["report"])
    scope = _checked_window(path, outcome["sha256"], outcome["cycles"], report, engine_build)
    if (scope != receipt.get("scope") or outcome["passed"] is not True
            or receipt["status"] != ("finished" if outcome["cycles"] is not None else "retryable")):
        raise ValueError(f"invalid simulator evidence for {receipt['case']}")
    return path


def checked_reference(path, catalog, engine_build):
    """Bind evaluator comparisons to the original per-case replay evidence."""
    from merlin.oot.grading import historical_cases

    record = historical_cases.timed_reference(path, catalog, engine_build)
    for name, row in record["cases"].items():
        directory = path.parent / name
        if m.read(directory / "outcome.json") != dict(row, engine=engine_build):
            raise ValueError(f"historical reference disagrees with the replay for {name}")
        elf = _checked_elf(directory / "forward.elf", path.parent, row["elf_sha256"])
        _checked_window(elf, row["elf_sha256"], row["cycles"], directory / "spike-timing.json", engine_build)
    return record


def _historical(coverage, catalog, reference, tree, design, device):
    from merlin.oot.grading import historical_cases
    from merlin.oot.grading.archive import ARCHIVE

    report = m.read(coverage)
    manifest = m.read(coverage.with_name(m.INDEX))
    identity = manifest["identity"]
    pins = device.option.pins()
    if (device.option.target != ARCHIVE["target"] or pins.get("agfi") != ARCHIVE["REFERENCE_AGFI"]
            or pins.get("hw_config") != ARCHIVE["REFERENCE_HW_CONFIG"]):
        raise ValueError("historical comparison requires the archived FPGA configuration")
    if (manifest["schema"] != m.SCHEMA or canonical_sha256({"schema": m.SCHEMA, "identity": identity}) != manifest["sha256"]
            or report["schema"] != "merlin.historical_replay" or report["measurement_sha256"] != manifest["sha256"]
            or identity["protocol"] != m.WARM_PROTOCOL or identity["candidate"] != tree
            or identity["spec"] != m.compiler_identity(design / "spec")
            or report["catalog_sha256"] != historical_cases.CATALOG_SHA256 or identity["panel_sha256"] != historical_cases.CATALOG_SHA256
            or sha256_file(catalog) != historical_cases.CATALOG_SHA256 or identity["baseline"] != sha256_file(reference)
            or report["historical_reference_sha256"] != identity["baseline"]):
        raise ValueError("historical evidence does not match the frozen compiler, platform, catalog or reference")
    original = checked_reference(reference, catalog, identity["engine"])
    expected = {c["case_id"]: c for c in m.read(catalog)["cases"]}
    if (original["name"] != report["historical_reference"] or len(report["cases"]) != len(expected)
            or {r["case"] for r in report["cases"]} != expected.keys()):
        raise ValueError("incomplete historical roster or changed comparison")
    for index, (row, program) in enumerate(zip(report["cases"], identity["programs"], strict=True)):
        case = row["case"]
        source = m.read(coverage.parent / "receipts" / "candidate" / f"{index:04d}.json")
        outcome = source["outcome"]
        candidate = row["candidate"]
        base = original["cases"][case]
        if (source["case"] != case or source["side"] != "candidate" or source["status"] != "finished"
                or source["measurement_sha256"] != manifest["sha256"] or outcome["program"] != case
                or program["name"] != case or row["family"] != expected[case]["family"]
                or candidate["passed"] is not True or outcome["passed"] is not True
                or candidate["elf_sha256"] != outcome["sha256"] or candidate["cycles"] != outcome["cycles"]
                or base.get("passed") is not True or not m.genuine_cycles(base.get("firesim_cycles"))
                or base["firesim_cycles"] != row["historical_firesim_cycles"]):
            raise ValueError(f"unmatched frozen historical evidence for {case}")
        path = _replay_elf(source, coverage.parent / "candidate" / f"{index:03d}", identity["engine"])
        yield path, dict(name=f"historical/{case}", tier="historical", family=row["family"], elf_sha256=outcome["sha256"],
                         protocol=identity["protocol"], model_cycles=outcome["cycles"],
                         useful_macs=expected[case]["useful_macs"], reference_cycles=base["firesim_cycles"])


def _controls(libraries, replay, coverage):
    """Admit stock controls only on the paired benchmark inputs, outside compiler development."""
    from merlin.oot.grading.historical_libraries import INVENTORY_SHA256, SYSTEMS
    from merlin.oot.grading.historical_cases import CATALOG_SHA256

    controls = m.read(libraries)
    manifest = m.read(libraries.with_name(m.INDEX))
    identity = manifest["identity"]
    candidate = m.read(coverage.with_name(m.INDEX))["identity"]
    cases = {row["name"].split("/", 1)[1]: row for _, row in replay}
    if (controls.get("schema") != "merlin.historical_library_replay"
            or manifest["schema"] != m.SCHEMA
            or manifest["sha256"] != canonical_sha256({"schema": m.SCHEMA, "identity": identity})
            or any(controls.get(k) != v for k, v in identity.items())
            or identity["inventory_sha256"] != INVENTORY_SHA256 or identity["catalog_sha256"] != CATALOG_SHA256
            or identity["protocol"] != candidate["protocol"] or identity["engine"] != candidate["engine"]
            or identity["toolchain"] != candidate["toolchains"][-1]
            or identity["programs"] != list(cases) or set(controls["systems"]) != set(SYSTEMS)):
        raise ValueError("stock controls differ from the pinned catalog, timing scope, toolchain or runner")
    for system in SYSTEMS:
        rows = controls["systems"][system]
        if rows.keys() != cases.keys():
            raise ValueError("incomplete control roster")
        for index, (case, benchmark) in enumerate(cases.items()):
            receipt = m.read(libraries.parent / "receipts" / system / f"{index:04d}.json")
            outcome = receipt["outcome"]
            row = rows[case]
            # Unsupported model timing (e.g. a hardware loop) is not a numerical failure.
            if (receipt["measurement_sha256"] != manifest["sha256"] or receipt["side"] != system
                    or receipt["case"] != case or outcome["program"] != case
                    or outcome["passed"] is not True or row["passed"] is not True
                    or row["elf_sha256"] != outcome["sha256"] or row["cycles"] != outcome["cycles"]):
                raise ValueError(f"unverified control for {system}/{case}")
            path = _replay_elf(receipt, libraries.parent / system / case, identity["engine"])
            yield path, dict(name=f"{system}/{case}", tier="control", system=system, case=case,
                             protocol=benchmark["protocol"], elf_sha256=row["elf_sha256"],
                             useful_macs=benchmark["useful_macs"], model_cycles=row["cycles"])


def prepare(run, design, coverage=None, catalog=None, reference=None, libraries=None):
    """Validate every input before reserving or contacting any FPGA."""
    if "MERLIN_LOOP_WORKSPACE" in os.environ:
        raise ValueError("FPGA replay is evaluator-only")
    commit, target, tree, verdict = _promotion(run)
    _verify_design(run, design)
    device = engine("firesim", target, sims=design / "sims")
    if (device.driver != "firesim" or device.fidelity != "fpga-sim" or device.option.target != target
            or not device.option.remote or not all(device.option.remote.get(k) for k in ("agfi", "hw_config"))
            or not 1 <= device.batch <= 3):
        raise ValueError("require a pinned FireSim declaration for the promoted design")
    tasks = list(_independent(run, verdict, tree))
    for _, row in tasks:
        if row["tier"] == "model-session" and device.limit() is not None:
            if not m.genuine_cycles(row["model_cycles"]) or row["model_cycles"] >= device.limit():
                raise ValueError("review the full session with MERLIN_FIRESIM_MAX_CYCLES=none before replay")
    if any((coverage, catalog, reference, libraries)) or "historical" in verdict["metrics_by_tier"]:
        if not all((coverage, catalog, reference)):
            raise ValueError("historical replay needs coverage, catalog and reference")
        replay = list(_historical(coverage, catalog, reference, tree, design, device))
        if "historical" in verdict["metrics_by_tier"]:
            graded = [(r["name"], r["elf_sha256"]) for _, r in tasks if r["tier"] == "historical"]
            if graded != [(r["name"], r["elf_sha256"]) for _, r in replay]:
                raise ValueError("historical replay and independent grade disagree")
            tasks = [(path, row) for path, row in tasks if row["tier"] != "historical"]
        tasks.extend(replay)
        if libraries:
            tasks.extend(_controls(libraries, replay, coverage))
    if not tasks or len({row["name"] for _, row in tasks}) != len(tasks):
        raise ValueError("empty or duplicated frozen cases")
    plan = dict(schema="merlin.frozen_fpga.v1", commit=commit, compiler_sha256=tree, target=target,
                grade_sha256=canonical_sha256(verdict),
                design_sha256=m.compiler_identity(design / "spec"), hardware=_hardware(device),
                limit=device.limit(), cases=[row for _, row in tasks])
    if reference:
        plan.update(reference=m.read(reference)["name"], reference_sha256=sha256_file(reference),
                    coverage_sha256=sha256_file(coverage))
    if libraries:
        plan.update(libraries_sha256=sha256_file(libraries))
    return plan, tasks, device


def _payload(directory, row):
    return f"program-{directory.name}-{row['elf_sha256']}.elf"


def _hardware(device):
    """The engine option with its host settings read (``{"env": NAME}``), as the platform reports them."""
    return device.option.to_dict() | {"remote": device.option.pins()}


def _validate_upload(receipt, row, hardware, directory, header, uart):
    """Follow the reviewed executable through the upload and slot boot command."""
    uploads = directory / f"{hardware['name']}.uploads"
    script = directory / f"{hardware['name']}.slot"
    if (sha256_file(uploads) != receipt["uploads_sha256"] or sha256_file(script) != receipt["slot_sha256"]):
        raise ValueError("changed FPGA submission")
    profile = receipt["profile"]
    prefix = profile["s3_prefix"]
    url = profile["uartlog"]
    slot = url.split("/")[-2] if "/" in url else ""
    program = slot_program(script.read_text(), slot)
    paths = [name for name, remote in uploads_from(uploads.read_text()).items() if remote == program]
    if (not prefix or not url.startswith(prefix.rstrip("/") + "/") or not url.endswith("/uartlog")
            or not slot.startswith("elf-run") or not slot.removeprefix("elf-run").isdecimal()
            or len(paths) != 1 or Path(paths[0]).name != _payload(directory, row)
            or paths[0] not in header.splitlines()[0].split()
            or ("+prog0=" in uart and slot_program(uart, slot) != program)):
        raise ValueError(f"FPGA boot image differs from the submitted ELF for {row['name']}")


def _validate(receipt, row, plan_id, hardware, limit, directory):
    profile = receipt["profile"]
    if (receipt["plan_sha256"] != plan_id or receipt["name"] != row["name"]
            or receipt["elf_sha256"] != row["elf_sha256"] or receipt["fidelity"] != "fpga-sim"
            or profile.get("pinned") is not True or not profile.get("uartlog")
            or profile.get("max_cycles") != limit
            or any(not same(profile.get(k), v) for k, v in hardware["remote"].items())):
        raise ValueError(f"unmatched FPGA evidence for {row['name']}")
    log = directory / f"{hardware['name']}.log"
    platform_log = directory / f"{hardware['name']}.hardware"
    if sha256_file(log) != receipt["log_sha256"] or sha256_file(platform_log) != receipt["hardware_sha256"]:
        raise ValueError("changed FPGA evidence")
    header, sep, uart = log.read_text().partition(f"# uartlog {profile['uartlog']}\n")
    pins = reported(uart, platform_log.read_text())
    if not sep or not header or any(pins.get(k) != profile[k] for k in hardware["remote"]):
        raise ValueError("FPGA logs do not identify the recorded platform")
    _validate_upload(receipt, row, hardware, directory, header, uart)
    passed, cycles, _ = interpret(uart, watchdog=False, limit=limit)
    if passed is not receipt["passed"]:
        raise ValueError("FPGA result disagrees with the hardware log")
    if "guests" in row:
        from merlin.oot.grading.sequence import timings

        if (not passed or uart.count("*** PASSED ***") != 1 or "*** FAILED ***" in uart
                or receipt.get("cycles") is not None or ", run Success," not in header):
            raise ValueError("sequence did not complete on FireSim")
        measured = timings(uart, [guest["elf_sha256"] for guest in row["guests"]])
        if receipt.get("guest_cycles") != measured:
            raise ValueError("changed sequence timings")
    elif (cycles != receipt["cycles"]
          or (passed and (uart.count(f"{MARKER} cycles=") != 1 or f"{MARKER} first mismatch:" in uart
                          or "*** FAILED ***" in uart or uart.count("*** PASSED ***") != 1))):
        raise ValueError("FPGA result disagrees with the hardware log")


def summary(plan, results):
    from merlin.oot.grading.run import geomean

    rows = []
    for row in plan["cases"]:
        receipt = results.get(row["name"])
        status, cycles = "pending", None
        if receipt:
            status = "failed" if receipt["passed"] is not True else "untimed"
            if receipt["passed"] is True and m.genuine_cycles(receipt["cycles"]):
                status, cycles = "timed", receipt["cycles"]
        entry = dict(row, status=status, fpga_cycles=cycles)
        if row["tier"] == "historical" and cycles:
            entry.update(speedup=row["reference_cycles"] / cycles, within_2pct=100 * cycles <= 102 * row["reference_cycles"])
        rows.append(entry)
    complete = all(r["status"] == "timed" for r in rows)
    historical = [r for r in rows if r["tier"] == "historical"]
    paired = [r for r in historical if r["status"] == "timed"]
    return dict(plan_sha256=canonical_sha256(plan), commit=plan["commit"], complete=complete,
                timed=sum(r["status"] == "timed" for r in rows), total=len(rows),
                historical_total=len(historical), paired=len(paired), within_2pct=sum(r["within_2pct"] for r in paired),
                historical_speedup=geomean([r["speedup"] for r in paired]) if historical and len(paired) == len(historical) else None,
                cases=rows)


def _submit(batch, device, out, plan_id):
    from shutil import copyfile

    jobs = []
    with TemporaryDirectory(prefix="merlin-fpga-") as scratch:
        for index, path, row in batch:
            dest = out / "receipts" / f"{index:04d}"
            dest.mkdir(parents=True, exist_ok=True)
            executable = Path(scratch) / _payload(dest, row)
            copyfile(path, executable)
            if sha256_file(executable) != row["elf_sha256"]:
                raise ValueError(f"ELF changed before submission for {row['name']}")
            outcome = Outcome(row["name"], row["tier"], {}, False)
            jobs.append(Job(executable, dest, device.option.target, outcome))
        with device.hold(label="frozen evaluation"):
            device.execute(None, jobs, timeout_s=1800)
        for job, (_, _, row) in zip(jobs, batch, strict=True):
            outcome = job.outcome
            result = dict(name=row["name"], plan_sha256=plan_id, elf_sha256=row["elf_sha256"],
                          fidelity=device.fidelity, passed=outcome.passed, cycles=outcome.cycles,
                          log_sha256=sha256_file(job.dest / f"{device.name}.log"),
                          uploads_sha256=sha256_file(job.dest / f"{device.name}.uploads"),
                          slot_sha256=sha256_file(job.dest / f"{device.name}.slot"),
                          hardware_sha256=sha256_file(job.dest / f"{device.name}.hardware"),
                          detail=outcome.detail, profile=outcome.profile)
            if "guests" in row:
                from merlin.oot.grading.sequence import timings

                log = (job.dest / f"{device.name}.log").read_text()
                result.update(cycles=None, guest_cycles=timings(log, [g["elf_sha256"] for g in row["guests"]]),
                              detail="One timed call per guest after its own warm-up")
            _validate(result, row, plan_id, _hardware(device), device.limit(), job.dest)
            m.write(job.dest / "result.json", result)


def evaluate(out, *, execute=False, **inputs):
    plan, tasks, device = prepare(**inputs)
    return _run_plan(out, plan, tasks, device, execute=execute)


def _run_plan(out, plan, tasks, device, *, execute):
    if (plan["hardware"] != _hardware(device) or plan["limit"] != device.limit()
            or plan["cases"] != [row for _, row in tasks] or not tasks):
        raise ValueError("planned executables or platform changed")
    plan_id = canonical_sha256(plan)
    with m.claim(out):
        manifest = out / "plan.json"
        if manifest.exists() and m.read(manifest) != plan:
            raise ValueError("FPGA inputs changed, use a separate output directory")
        if not manifest.exists():
            if execute:
                raise ValueError("review a plan before executing it")
            m.write(manifest, plan)
        results, pending = {}, []
        for index, (path, row) in enumerate(tasks):
            saved = out / "receipts" / f"{index:04d}" / "result.json"
            if saved.is_file():
                result = m.read(saved)
                _validate(result, row, plan_id, plan["hardware"], plan["limit"], saved.parent)
                results[row["name"]] = result
            else:
                pending.append((index, path, row))

        def checkpoint():
            report = summary(plan, results)
            m.write(out / "status.json", report)
            return report

        report = checkpoint()
        if execute and pending:
            if os.getenv("MERLIN_ALLOW_FPGA") != "1":
                raise ValueError("set MERLIN_ALLOW_FPGA=1 to submit frozen executables")
            for start in range(0, len(pending), device.batch):
                batch = pending[start:start + device.batch]
                _submit(batch, device, out, plan_id)
                for index, _, row in batch:
                    result = m.read(out / "receipts" / f"{index:04d}" / "result.json")
                    results[row["name"]] = result
                report = checkpoint()
        return report
