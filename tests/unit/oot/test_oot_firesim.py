"""The FireSim engine with a fake ``fpga-run-elf`` and a fake results bucket: no AWS, no FPGA."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.oot import engines
from merlin.oot.engines import declarations
from merlin.oot.engines.drivers import firesim
from merlin.oot.grading import run as execution

SIMS = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/sims"
OPTION = declarations.option(SIMS, "firesim")
RESULTS = "s3://example-bucket/firesim-runs/"
AGFI = "agfi-0123456789abcdef0"

BUCKET = "s3://bucket"
TS = "20261129T080000Z"
PREFIX = f"{BUCKET}/firesim-runs/{TS}/"
STARTED = datetime(2026, 11, 29, 7, 50, tzinfo=timezone.utc)
HW = "RuntimeHWConfig: firesim_rocket_singlecore_gemmini_no_nic_l2_llc4mb_ddr3\nAGFI: agfi-0123456789abcdef0\n"


@pytest.fixture(autouse=True)
def host_settings(monkeypatch):
    """The account's results prefix and image id, which the declaration leaves to the host."""
    monkeypatch.setenv("MERLIN_EXT_FIRESIM_RESULTS", RESULTS)
    monkeypatch.setenv("MERLIN_EXT_GEMMINI_AGFI", AGFI)


def uartlog(slot: int, file: str, body: str, *, end: str = "*** PASSED *** after 44104832 cycles") -> str:
    return (
        f'Script started [COMMAND="sudo ./FireSim-f2 +permissive +prog0=elf-run{slot}-{file}"]\n'
        "AFI ID for Slot  0: agfi-0123456789abcdef0\nCommencing simulation.\n"
        f"{body}\nSimulation complete.\n{end}\n\nEmulation Performance Summary\n"
        "Wallclock Time Elapsed: 0.4 s\nHost Frequency: 110.000 MHz\nEffective Target Frequency: 109.657 MHz\n"
    )


class Bucket:
    """A results bucket holding an older run and this one, plus a WATCHDOG.txt left by an earlier run."""

    def __init__(self, logs: dict[str, str], *, hw: str = HW, watchdog: str | None = None):
        self.objects = {
            f"{PREFIX}2026-11-18--14-07-41-elf-run/elf-run0/sim-run.sh": "+prog0=elf-run0-old-20261118140036-0.elf",
            f"{PREFIX}2026-11-18--14-07-41-elf-run/elf-run0/uartlog": "old",
            f"{PREFIX}WATCHDOG.txt": watchdog or "WATCHDOG_KILLED: no progress for 15min @ 2026-11-18T14:24:07Z",
        }
        for slot, (file, log) in enumerate(logs.items()):
            run = f"{PREFIX}2026-11-29--07-55-00-elf-run/elf-run{slot}/"
            self.objects |= {run + "sim-run.sh": "#!/usr/bin/env bash\nscreen -S fsim0 -d -m bash -c \"script -f -c 'stty intr ^] && sudo "
                             f"./FireSim-f2 +slotid=0 +prog0=elf-run{slot}-{file}   && stty intr ^c' uartlog\"; sleep 1\n",
                             run + "uartlog": log, run + "HW_CFG_SUMMARY": hw}  # fmt: skip

    def list(self, url):
        return [k for k in self.objects if k.startswith(url)]

    def prefixes(self, url):
        self.listed = url  # the pinned results root
        return [PREFIX.replace(TS, "20261128T235959Z"), PREFIX]

    def read(self, url):
        return self.objects[url]


class Wrapper:
    """``fpga-run-elf``: records each call and prints what the real wrapper prints."""

    def __init__(self, logs_for, *, returncode: int = 0, results: bool = True):
        self.calls, self.logs_for, self.returncode, self.results = [], logs_for, returncode, results

    def __call__(self, argv, timeout_s, log):
        self.calls.append((argv, timeout_s))
        name, elfs = argv[argv.index("-n") + 1], argv[5:] if "--max-cycles" in argv else argv[3:]
        files = [f"{name}-20261129075000-{i}.elf" for i in range(len(elfs))]
        lines = [f">> upload {e} -> s3://bucket/firesim-elfs/{f}" for e, f in zip(elfs, files, strict=True)]
        lines += [">> starting manager i-0", "   SSM cmd: 1234-abcd   (re-attach: ...)", ">> run: Success"]
        if self.results:
            lines.append(f"=== FsimRunElf complete (elf=x; results -> {PREFIX}) ===")
        lines.append(">> stopping manager")
        self.logs_for(files)
        log.write_text("\n".join(lines))
        return firesim.Submission(self.returncode, "\n".join(lines), STARTED, 270.0)


def passing(slot, file, cycles=678):
    return uartlog(slot, file, f"merlin-oot-run cycles={cycles} mismatches=0")


def engine_with(make_log, monkeypatch, *, hw=HW, watchdog=None, returncode=0, results=True):
    """A FireSim engine whose wrapper and bucket are fakes; ``make_log(slot, file)`` gives each ELF's uartlog."""
    monkeypatch.setenv("MERLIN_FINAL", "1")
    monkeypatch.setenv("MERLIN_EXT_FIRESIM_RESULTS", RESULTS)  # for callers outside this module's fixture
    monkeypatch.setenv("MERLIN_EXT_GEMMINI_AGFI", AGFI)
    holder = {}

    def logs_for(files):
        holder["bucket"].__init__({f: make_log(i, f) for i, f in enumerate(files)}, hw=hw, watchdog=watchdog)

    holder["bucket"] = Bucket({})
    wrapper = Wrapper(logs_for, returncode=returncode, results=results)
    engine = firesim.FireSim(OPTION, submitter=wrapper, s3=holder["bucket"], which=lambda name: f"/bin/{name}",
                             aws_check=lambda: None)  # fmt: skip
    return engine, wrapper


def jobs(tmp_path, n):
    out = []
    for i in range(n):
        dest = tmp_path / "final-firesim-seed1" / f"matmul_{i}"
        dest.mkdir(parents=True)
        (dest / f"matmul_{i}.elf").write_bytes(b"\x7fELF")
        outcome = execution.Outcome(f"matmul_{i}", "matmul", {}, False)
        out.append(engines.Job(dest / f"matmul_{i}.elf", dest, "gemmini", outcome))
    return out


def test_firesim_is_gemminis_fpga_sim_option_with_batches_of_three():
    engine = engines.build(OPTION)
    assert (engine.fidelity, engine.batch, engine.driver) == ("fpga-sim", 3, "firesim")
    assert OPTION.file.name == "fpga-sim.json" and OPTION.binaries == {}
    assert OPTION.remote["hw_config"].startswith("firesim_") and engine.wrapper == "fpga-run-elf"
    assert OPTION.run["results"] == {"env": "MERLIN_EXT_FIRESIM_RESULTS"}  # no account data in the declaration
    assert OPTION.remote["agfi"] == {"env": "MERLIN_EXT_GEMMINI_AGFI"} and OPTION.pins()["agfi"] == AGFI


def test_unset_host_settings_stop_the_run_before_submission(monkeypatch):
    monkeypatch.setenv("MERLIN_FINAL", "1")
    engine = firesim.FireSim(OPTION, which=lambda name: f"/bin/{name}", aws_check=lambda: None, s3=object())
    for unset in ("MERLIN_EXT_GEMMINI_AGFI", "MERLIN_EXT_FIRESIM_RESULTS"):  # in no environment and no .env
        monkeypatch.setattr(declarations.designs, "env", lambda name, design, unset=unset: None if name == unset else "x")
        with raises(engines.ToolsMissing, contains=f"${unset} is not set (environment, gemmini/.env or root .env)"):
            engine.command(None, Path("a.elf"))


def test_it_refuses_outside_final_tiers(monkeypatch):
    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    monkeypatch.delenv("MERLIN_ALLOW_FPGA", raising=False)
    engine = firesim.FireSim(OPTION, which=lambda name: f"/bin/{name}", aws_check=lambda: None, s3=object())
    with raises(firesim.EngineUnavailable, contains="only in final grader tiers"):
        engine.command(None, Path("a.elf"))
    monkeypatch.setenv("MERLIN_ALLOW_FPGA", "1")
    argv = engine.command(None, Path("x/matmul_0.elf"))
    assert argv == ["/bin/fpga-run-elf", "-n", "matmul_0", "--max-cycles", "2000000000", "x/matmul_0.elf"]


def test_a_host_without_the_wrapper_or_aws_lacks_the_engine(monkeypatch):
    monkeypatch.setenv("MERLIN_FINAL", "1")
    with raises(engines.ToolsMissing, contains="no fpga-run-elf"):
        firesim.FireSim(OPTION, which=lambda name: None, aws_check=lambda: None, s3=object()).command(None, Path("a"))
    no_aws = firesim.FireSim(OPTION, which=lambda name: name, aws_check=lambda: "no aws CLI on PATH", s3=object())
    with raises(engines.ToolsMissing, contains="no aws CLI"):
        no_aws.command(None, Path("a"))
    with raises(engines.ToolsMissing, contains="declares simulators for gemmini, not rvv"):
        declarations.choose("rvv", engine="firesim", sims=SIMS)


def test_the_max_cycles_backstop_fits_firesims_atoi(monkeypatch):
    monkeypatch.setenv("MERLIN_FIRESIM_MAX_CYCLES", str(10**12))
    assert firesim.max_cycles() == 2**31 - 1
    monkeypatch.setenv("MERLIN_FIRESIM_MAX_CYCLES", "5000000")
    assert firesim.max_cycles() == 5_000_000
    monkeypatch.delenv("MERLIN_FIRESIM_MAX_CYCLES")
    assert firesim.max_cycles(OPTION.run["max_cycles"]) == 2_000_000_000


def test_no_cycle_limit_leaves_the_flag_out(tmp_path, monkeypatch):
    from merlin.oot import cli

    monkeypatch.setenv("MERLIN_FIRESIM_MAX_CYCLES", "5000")
    parser = __import__("argparse").ArgumentParser()
    cli._simulator_options(parser, "functional")
    cli._simulator(parser.parse_args(["--max-cycles", "none"]))  # what qualify --max-cycles none does
    assert firesim.max_cycles(OPTION.run["max_cycles"]) is None
    engine, wrapper = engine_with(lambda slot, file: passing(slot, file, 600 + slot), monkeypatch)
    engine.execute(None, jobs(tmp_path, 1), 300)
    argv, _ = wrapper.calls[0]
    assert "--max-cycles" not in argv and argv[:3] == ["/bin/fpga-run-elf", "-n", "merlin-final-firesim-seed1"]
    assert "timed out" in firesim.interpret("*** FAILED *** simulation timed out", watchdog=False, limit=None)[2]
    with pytest.raises(SystemExit):
        parser.parse_args(["--max-cycles", "0"])


def test_up_to_three_elfs_go_in_one_submission_and_each_finds_its_uartlog(tmp_path, monkeypatch):
    engine, wrapper = engine_with(lambda slot, file: passing(slot, file, 600 + slot), monkeypatch)
    batch = jobs(tmp_path, 4)
    engine.execute(None, batch, 300)
    assert [len(argv) - 5 for argv, _ in wrapper.calls] == [3, 1]
    argv, timeout_s = wrapper.calls[0]
    assert argv[:5] == ["/bin/fpga-run-elf", "-n", "merlin-final-firesim-seed1", "--max-cycles", "2000000000"]
    assert timeout_s == firesim.MIN_WAIT_S  # never a short wait: the wrapper must tear the F2 down itself
    first = batch[0].outcome
    assert (first.passed, first.cycles) == (True, 600) and batch[2].outcome.cycles == 602
    assert first.profile["s3_prefix"] == PREFIX and first.profile["job"] == "merlin-final-firesim-seed1"
    assert first.profile["hw_config"] == "firesim_rocket_singlecore_gemmini_no_nic_l2_llc4mb_ddr3"
    assert first.profile["agfi"] == "agfi-0123456789abcdef0" and first.profile["pinned"] is True
    assert first.profile["target_cycles"] == 44104832 and first.profile["ssm_command"] == "1234-abcd"
    assert first.profile["uartlog"].endswith("/elf-run0/uartlog")
    log = (batch[0].dest / "firesim.log").read_text()
    assert "merlin-oot-run cycles=600" in log and f"# uartlog {PREFIX}" in log
    assert (batch[0].dest / "fpga-run-elf.log").is_file()


def test_the_results_prefix_is_found_when_the_wrapper_output_lost_it(tmp_path, monkeypatch):
    engine, _ = engine_with(passing, monkeypatch, results=False)
    batch = jobs(tmp_path, 2)
    engine.execute(None, batch, 300)
    assert all(j.outcome.passed for j in batch) and batch[1].outcome.profile["s3_prefix"] == PREFIX
    assert engine.s3.listed == RESULTS  # runs before submission ignored


@pytest.mark.parametrize("code", [3, 4, 75])
def test_a_busy_f2_is_a_grader_error(tmp_path, monkeypatch, code):
    engine, _ = engine_with(passing, monkeypatch, returncode=code)
    with raises(firesim.FpgaBusy, contains=f"exit {code}") as raised:
        engine.execute(None, jobs(tmp_path, 1), 300)
    assert isinstance(raised.value, engines.ToolsMissing)  # so `merlin oot run --verdict` exits 2


def test_a_failing_wrapper_or_missing_results_is_a_grader_error(tmp_path, monkeypatch):
    engine, _ = engine_with(passing, monkeypatch, returncode=1)
    with raises(firesim.EngineUnavailable, contains="exit 1"):
        engine.execute(None, jobs(tmp_path / "a", 1), 300)
    engine, wrapper = engine_with(passing, monkeypatch)
    wrapper.logs_for = lambda files: None  # the run left nothing in the bucket
    with raises(firesim.EngineUnavailable, contains="results for 0/1"):
        engine.execute(None, jobs(tmp_path / "b", 1), 300)


def test_a_hang_killed_by_the_watchdog_is_a_failing_program(tmp_path, monkeypatch):
    def hung(slot, file):
        if slot == 1:
            return passing(slot, file)
        killed = 'bash: line 1:  3020 Killed  sudo ./FireSim-f2 ...\nScript done [COMMAND_EXIT_CODE="137"]'
        return uartlog(slot, file, "tsibridge_t::tick skipping tick", end=killed)

    engine, _ = engine_with(hung, monkeypatch, watchdog="WATCHDOG_KILLED: no progress @ 2026-11-29T08:10:00Z")
    batch = jobs(tmp_path, 2)
    engine.execute(None, batch, 300)
    assert not batch[0].outcome.passed and "stall watchdog" in batch[0].outcome.detail
    assert batch[1].outcome.passed  # the other FPGA's program still counts


def test_a_stale_watchdog_file_does_not_condemn_a_run():
    bucket = Bucket({})
    assert not firesim.watchdog_fired(bucket, PREFIX, bucket.list(PREFIX), STARTED)


def test_each_elf_is_matched_by_its_uploaded_name_in_the_newest_runs():
    bucket = Bucket({"s1.elf-20261129075000-0.elf": "log0", "s1.elf-20261129075000-1.elf": "log1"})
    files = ["s1.elf-20261129075000-1.elf", "s1.elf-20261129075000-0.elf"]
    slots = firesim.locate(bucket, PREFIX, files, bucket.list(PREFIX))
    assert {f: s.url.rsplit("/", 2)[-2] for f, s in slots.items()} == {files[0]: "elf-run1", files[1]: "elf-run0"}
    assert firesim.locate(bucket, PREFIX, ["missing.elf"], bucket.list(PREFIX)) == {}


def test_uartlogs_are_read_strictly():
    ok = passing(0, "f.elf", 41)
    assert firesim.interpret(ok, watchdog=False, limit=9) == (True, 41, "41 cycles")
    body = "merlin-oot-run first mismatch: out[3] = 1, expected 2\nmerlin-oot-run cycles=50 mismatches=2"
    wrong = uartlog(0, "f", body, end="*** FAILED *** (code = 1) after 9 cycles")
    passed, cycles, detail = firesim.interpret(wrong, watchdog=False, limit=9)
    assert (passed, cycles) == (False, 50) and "2 output elements wrong" in detail
    trap = uartlog(0, "f", "", end="*** FAILED *** (code = 1337) after 9 cycles")
    assert not firesim.interpret(trap, watchdog=False, limit=9)[0]
    timeout = uartlog(0, "f", "", end="*** FAILED *** simulation timed out after 5000 cycles")
    assert "--max-cycles 5000" in firesim.interpret(timeout, watchdog=False, limit=5000)[2]
    assert firesim.reported(ok, HW) == {"hw_config": "firesim_rocket_singlecore_gemmini_no_nic_l2_llc4mb_ddr3",
                                         "agfi": "agfi-0123456789abcdef0", "host_mhz": 110.0}  # fmt: skip


def test_the_host_clock_matches_its_pin_within_its_jitter():
    # Real runs on the same F2 image reported 110.000, 110.001 and 110.002 MHz.
    assert firesim.same(110.001, 110.0) and firesim.same(110.002, 110.0)
    assert not firesim.same(100.0, 110.0) and not firesim.same("agfi-1", "agfi-2")


def test_a_platform_other_than_the_pinned_one_is_a_grader_error(tmp_path, monkeypatch):
    other = HW.replace("agfi-0123456789abcdef0", "agfi-0ffffffffffffffff")
    engine, _ = engine_with(passing, monkeypatch, hw=other)
    batch = jobs(tmp_path / "a", 1)
    with raises(firesim.PinMismatch, contains="agfi: pinned 'agfi-0123456789abcdef0'"):
        engine.execute(None, batch, 300)
    assert batch[0].outcome.profile["pinned"] is False and engine.engine_build()["pinned"] is False
    engine, _ = engine_with(passing, monkeypatch, hw=other)
    batch = jobs(tmp_path / "b", 1)
    batch[0].unpinned = True  # merlin oot run --unpinned
    engine.execute(None, batch, 300)
    assert batch[0].outcome.passed and batch[0].outcome.profile["pinned"] is False


def test_the_cli_reports_a_refused_fpga_run_as_a_grader_error(tmp_path, monkeypatch, capsys):
    from merlin.oot import cli

    monkeypatch.delenv("MERLIN_FINAL", raising=False)
    monkeypatch.delenv("MERLIN_ALLOW_FPGA", raising=False)
    monkeypatch.setattr(execution.Tools, "find", classmethod(lambda cls, *, repo: execution.Tools(tmp_path, tmp_path)))
    monkeypatch.setattr(execution, "load", lambda repo: type("M", (), {"target": "gemmini"})())
    monkeypatch.setattr(execution, "resolve", lambda repo: None)
    assert cli.main(["run", str(tmp_path), "--engine", "firesim", "--out", str(tmp_path / "o"), "--verdict"]) == 2
    assert "final grader tiers" in capsys.readouterr().err


def test_the_gemmini_compiler_experiment_opts_into_the_fpga_tier_with_its_own_config(tmp_path):
    from merlin.agent import stages
    from merlin.agent.config import load_config, read_settings

    experiment = Path(__file__).resolve().parents[3] / "tests/fixtures/agent/gemmini/compiler"
    base, fpga = (read_settings(experiment / name) for name in ("run.yaml", "run-fpga.yaml"))
    tier = fpga["grader"]["tiers"].pop()
    assert fpga == base
    assert tier["final"] is True and tier["exclusive"] == "fpga" and "fpga-sim" in tier["argv"]
    assert "--whole-phase" in tier["argv"] and tier["argv"][tier["argv"].index("--max-cycles") + 1] == "none"
    assert all("fpga-sim" not in t["argv"] for t in base["grader"]["tiers"])  # opt-in: run.json never reaches the F2
    config = load_config(experiment / "run-fpga.yaml", run_dir=tmp_path / "run")
    plan = stages.load(experiment / "run-fpga.yaml", config)
    assert plan.tier(tier["name"]).final
    assert all(tier["name"] not in (*s.tiers, *s.confirm) for s in plan.stages)


def test_a_pinned_platform_can_require_reported_identity(tmp_path, monkeypatch):
    engine, _ = engine_with(
        lambda slot, file: passing(slot, file).replace("AFI ID for Slot  0: agfi-0123456789abcdef0", ""),
        monkeypatch,
        hw="",
    )
    engine.option = replace(engine.option, run={**engine.option.run, "require_reported_identity": True})
    assert engine.engine_build()["pinned"] is False
    with raises(firesim.PinMismatch, contains="agfi"):
        engine.execute(None, jobs(tmp_path, 1), 300)


def test_firesim_refuses_authoring_and_intermediate_confirmation(monkeypatch):
    engine = firesim.FireSim(OPTION, which=lambda name: name, aws_check=lambda: None, s3=object())
    monkeypatch.setenv("MERLIN_LOOP_WORKSPACE", "compiler")
    monkeypatch.setenv("MERLIN_ALLOW_FPGA", "1")
    monkeypatch.setenv("MERLIN_FINAL", "1")
    monkeypatch.delenv("MERLIN_FROZEN_EVALUATION", raising=False)
    with raises(firesim.EngineUnavailable, contains="frozen compiler"):
        engine.command(None, Path("x.elf"))
    monkeypatch.setenv("MERLIN_FROZEN_EVALUATION", "1")
    assert engine.command(None, Path("x.elf"))[0] == "fpga-run-elf"
