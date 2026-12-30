"""FireSim: a SoC bitstream on an AWS F2 FPGA, through a wrapper command you provide.

Merlin does not ship the wrapper. It is a command on ``PATH`` (``fpga-run-elf`` unless the
declaration names another) that serves one F2 slot without a queue. ``WRAPPER [-n NAME]
[--max-cycles N] ELF [ELF2] [ELF3]`` holds a local lock, refuses while another FireSim command is active
(exit 3, 4 or 75), uploads each ELF to ``s3://<bucket>/firesim-elfs/<NAME>-<TS>-<i>.elf``,
starts the manager, runs up to three ELFs on one FPGA each, stops the manager and prints
``results -> s3://<bucket>/firesim-runs/<TS>/``. That prefix holds every run the manager
has kept; this run's ELFs are the ``<date>-elf-run/elf-run<slot>/`` directories whose
``sim-run.sh`` names the uploaded file (``+prog0=elf-run<slot>-<NAME>-<TS>-<i>.elf``), each
with a ``uartlog`` (the harness's output and FireSim's ``*** PASSED/FAILED ***`` line) and
a ``HW_CFG_SUMMARY`` (hardware config and AGFI).

The declaration's ``run`` names the ``wrapper``, the AWS ``region`` (default ``us-west-2``), the ``results`` prefix,
``batch`` (ELFs per submission) and ``max_cycles``; ``remote`` the platform identifiers a run
must report (hardware config, AGFI, host clock).

In a study, FireSim requires the frozen held-out evaluator. A standalone
operator may explicitly opt in outside a study. A busy slot or a failing
wrapper is a grader error (:class:`EngineUnavailable`, a ``ToolsMissing``); a program
the stall watchdog kills is a failing program. The wrapper runs in its own session and is
never killed, so it always tears the F2 down itself.

Cycle counts are the harness's cycle-counter delta on the FPGA's memory system; they do not
compare with cycle-accurate ones.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from merlin.common.text import portable_name
from merlin.oot.engines.base import Engine, Job, ToolsMissing, read_result, register

WRAPPER = "fpga-run-elf"  # the default; a declaration may name another
BUSY = (3, 4, 75)
ALLOW_ENV = "MERLIN_ALLOW_FPGA"
MAX_CYCLES_ENV = "MERLIN_FIRESIM_MAX_CYCLES"
# FireSim reads +max-cycles with atoi, so the backstop must fit an int. 2e9 target cycles is under 30 s of FPGA time.
MAX_CYCLES_LIMIT = 2**31 - 1
DEFAULT_MAX_CYCLES = 2_000_000_000
# Launch, infrasetup and teardown take about 4.5 minutes; a hang holds the F2 until the 15-minute stall watchdog.
MIN_WAIT_S = 1800.0
STALL_WATCHDOG = "the run stopped advancing and the 15-minute stall watchdog killed it (a hang"


class EngineUnavailable(ToolsMissing):
    """The F2 could not run the job (busy, or an infrastructure failure): a grader error, not a failing program."""


class FpgaBusy(EngineUnavailable):
    """Another FireSim job holds the machine's single F2 slot."""


class PinMismatch(EngineUnavailable):
    """The platform reported a hardware config, image or clock other than the pinned one."""


@dataclass
class Submission:
    """What one ``fpga-run-elf`` call printed, its exit status, and when it started (UTC)."""

    returncode: int
    stdout: str
    started: datetime
    seconds: float


def submit(argv: list[str], timeout_s: float, log: Path) -> Submission:
    """Run the wrapper in its own session (a grader timeout never kills it) and wait up to ``timeout_s``."""
    started = datetime.now(timezone.utc)
    clock = time.monotonic()
    with log.open("w") as out:
        proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, text=True)  # fmt: skip
        try:
            returncode = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            command = _word(log.read_text(), "SSM cmd:")
            attach = f"; re-attach: {Path(argv[0]).name} --resume-command {command}" if command else ""
            raise EngineUnavailable(
                f"{Path(argv[0]).name} still running after {timeout_s:.0f}s; left running so it tears the F2 down "
                "itself "
                f"(log {log}{attach})"
            ) from None
    return Submission(returncode, log.read_text(), started, round(time.monotonic() - clock, 1))


class S3:
    """Read-only access to the results bucket through the ``aws`` CLI."""

    def __init__(self, region: str = "us-west-2"):
        self.region = region

    def _aws(self, *args: str) -> str:
        proc = subprocess.run(["aws", *args, "--region", self.region], capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise EngineUnavailable(f"aws {' '.join(args[:3])}: {proc.stderr.strip()[-300:]}")
        return proc.stdout

    def list(self, url: str) -> list[str]:
        """Every object URL under ``url`` (``s3://bucket/prefix/``)."""
        bucket = url.removeprefix("s3://").split("/", 1)[0]
        listing = self._aws("s3", "ls", "--recursive", url)
        return [f"s3://{bucket}/{line.split(None, 3)[3]}" for line in listing.splitlines() if len(line.split()) >= 4]

    def prefixes(self, url: str) -> list[str]:
        """The ``PRE`` entries directly under ``url``."""
        return [
            url + line.split()[1] for line in self._aws("s3", "ls", url).splitlines() if line.split()[:1] == ["PRE"]
        ]

    def read(self, url: str) -> str:
        return self._aws("s3", "cp", url, "-")


def _aws_ready() -> str | None:
    """Why AWS is unusable from this host, or None (checked once per process)."""
    if shutil.which("aws") is None:
        return "no aws CLI on PATH"
    try:
        proc = subprocess.run(["aws", "sts", "get-caller-identity", "--output", "text"], capture_output=True,
                              text=True, timeout=60)  # fmt: skip
    except subprocess.TimeoutExpired:
        return "aws sts get-caller-identity timed out"
    return None if proc.returncode == 0 else f"aws credentials unavailable: {proc.stderr.strip()[-200:]}"


def label(jobs: list[Job]) -> str:
    """The ``-n`` name for a submission: the run directory's name, as the wrapper's key pattern allows."""
    clean = portable_name(f"merlin-{jobs[0].dest.parent.name or jobs[0].elf.stem}", replacement="")
    return clean[:48]


def max_cycles(declared: int | None = None) -> int | None:
    """``$MERLIN_FIRESIM_MAX_CYCLES``, else the declaration's ``run.max_cycles``, capped at what FireSim reads.

    ``none`` (``merlin oot run|qualify --max-cycles none``) is no limit: None, and the wrapper gets no
    ``--max-cycles`` (a whole model can run past 2^31 cycles; the stall watchdog still stops a hang).
    """
    given = os.environ.get(MAX_CYCLES_ENV, "").strip()
    if given.lower() == "none":
        return None
    value = int(given or declared or DEFAULT_MAX_CYCLES)
    return max(1, min(value, MAX_CYCLES_LIMIT))


def _limit_args(limit: int | None) -> list[str]:
    return [] if limit is None else ["--max-cycles", str(limit)]


# ---- reading what a run reports ---------------------------------------------------------------


def _values(text: str, marker: str):
    for line in text.splitlines():
        _, found, value = line.partition(marker)
        if found and value.strip():
            yield value.strip()


def _word(text: str, marker: str) -> str | None:
    value = next(_values(text, marker), None)
    return value.split(maxsplit=1)[0] if value else None


def _number(text: str, marker: str, unit: str) -> float | None:
    for tail in _values(text, marker):
        value, separator, _ = tail.partition(unit)
        value = value.strip()
        if separator and value.replace(".", "", 1).isdecimal():
            return float(value)
    return None


def reported(uartlog: str, hw_summary: str) -> dict[str, Any]:
    """The platform identifiers a run reports: hardware config, AGFI and host clock."""
    found: dict[str, Any] = {}
    if config := _word(hw_summary, "RuntimeHWConfig:"):
        found["hw_config"] = config
    agfi = _word(hw_summary, "AGFI:")
    if not agfi:
        for line in _values(uartlog, "AFI ID for Slot"):
            slot, colon, value = line.partition(":")
            if colon and slot.strip().isdecimal() and value.strip():
                agfi = value.split()[0]
                break
    if agfi and agfi.startswith("agfi-"):
        found["agfi"] = agfi
    if (clock := _number(uartlog, "Host Frequency:", "MHz")) is not None:
        found["host_mhz"] = clock
    return found


def same(reported_value: Any, pinned: Any) -> bool:
    """A reported identifier matches its pin: strings exactly, clocks within 0.1% (FireSim's reading jitters)."""
    if isinstance(pinned, float) and isinstance(reported_value, int | float):
        return abs(reported_value - pinned) <= 1e-3 * pinned
    return reported_value == pinned


def measurements(uartlog: str) -> dict[str, Any]:
    """FireSim's own figures for the whole run (boot included): target cycles, wall time, effective clock."""
    found: dict[str, Any] = {}
    for line in uartlog.splitlines():
        if "*** PASSED ***" in line or "*** FAILED ***" in line:
            _, marker, tail = line.partition("after ")
            count, unit, _ = tail.partition(" cycles")
            if marker and unit and count.isdecimal():
                found["target_cycles"] = int(count)
                break
    if (wall := _number(uartlog, "Wallclock Time Elapsed:", "s")) is not None:
        found["fpga_wall_s"] = wall
    if (clock := _number(uartlog, "Effective Target Frequency:", "MHz")) is not None:
        found["effective_mhz"] = clock
    return found


def interpret(uartlog: str, *, watchdog: bool, limit: int | None) -> tuple[bool, int | None, str]:
    """(passed, cycles, detail) for one ELF's uartlog."""
    failures = (tail.partition(")")[0] for tail in _values(uartlog, "*** FAILED *** (code = "))
    code = next((int(value) for value in failures if value.isdecimal()), None)
    if code is not None:
        return read_result(uartlog, code, "firesim")
    if "*** PASSED ***" in uartlog:
        return read_result(uartlog, 0, "firesim")
    if "*** FAILED *** simulation timed out" in uartlog:
        passed, cycles, detail = read_result(uartlog, 1, "firesim")
        reached = f"reached --max-cycles {limit}" if limit else "timed out"
        return False, cycles, f"firesim: {reached} before the program exited; {detail}"
    else:
        passed, cycles, detail = read_result(uartlog, 1, "firesim")
        killed = watchdog or "Killed" in uartlog or 'COMMAND_EXIT_CODE="137"' in uartlog
        if killed and not passed:
            return False, cycles, f"firesim: {STALL_WATCHDOG}, e.g. an accelerator DMA wait that never completes)"
        return False, cycles, detail


@dataclass
class Slot:
    """Where one ELF's results are: ``<prefix><date>-elf-run/elf-run<slot>/``."""

    url: str
    program: str
    script: str


def uploads_from(output: str) -> dict[str, str]:
    """Recover a unique remote object for each local input to the wrapper."""
    uploads = {}
    for row in _values(output, ">> upload "):
        local, arrow, remote = row.partition(" -> ")
        root, bucket, file = remote.partition("/firesim-elfs/")
        if arrow and bucket and root.startswith("s3://") and file:
            name = file.split()[0]
            if local in uploads or name in uploads.values():
                raise EngineUnavailable("ambiguous FireSim ELF upload")
            uploads[local] = name
    return uploads


def slot_program(text: str, slot: str) -> str | None:
    """Read the boot argument in a doubly quoted simulator command."""
    if text.count("+prog0=") != 1:
        return None
    argument = _word(text, "+prog0=")
    if argument and argument.startswith(f"{slot}-"):
        return argument[len(slot) + 1:].rstrip("\"']")
    return None


def _slot_script(key: str) -> bool:
    parts = key.rsplit("/", 2)
    return (len(parts) == 3 and parts[2] == "sim-run.sh" and parts[1].startswith("elf-run")
            and parts[1].removeprefix("elf-run").isdecimal())


def locate(s3, prefix: str, files: list[str], keys: list[str]) -> dict[str, Slot]:
    """Each uploaded file's result directory among ``keys`` (the objects under ``prefix``), newest run first."""
    scripts = sorted((key for key in keys if _slot_script(key)), reverse=True)
    found: dict[str, Slot] = {}
    runs_seen: list[str] = []
    for script in scripts:
        run_dir = script.rsplit("/", 2)[0]
        if run_dir not in runs_seen:
            if len(runs_seen) == 3 or len(found) == len(files):
                break
            runs_seen.append(run_dir)
        text = s3.read(script)
        file = slot_program(text, script.rsplit("/", 2)[1])
        if file in files and file not in found:
            found[file] = Slot(script.rsplit("/", 1)[0] + "/", file, text)
    return found


def watchdog_fired(s3, prefix: str, keys: list[str], since: datetime) -> bool:
    """Whether the prefix's WATCHDOG.txt (kept across runs) records a kill after ``since``."""
    url = prefix + "WATCHDOG.txt"
    if url not in keys:
        return False
    for stamp in _values(s3.read(url), "@"):
        try:
            when = datetime.strptime(stamp[:20], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if when >= since:
            return True
    return False


# ---- the engine -------------------------------------------------------------------------------


@register
class FireSim(Engine):
    driver = "firesim"
    batch_default = 3

    def __init__(self, option, *, submitter: Callable[[list[str], float, Path], Submission] = submit, s3=None,
                 which: Callable[[str], str | None] = shutil.which,
                 aws_check: Callable[[], str | None] | None = None):  # fmt: skip
        super().__init__(option)
        self.submitter = submitter
        self.s3 = s3 if s3 is not None else S3(option.run.get("region", "us-west-2"))
        self.which = which
        self._aws_check = aws_check or _aws_ready
        self._aws_problem: str | None | bool = False  # False: not checked yet
        self.last_reported: dict[str, Any] = {}

    @property
    def wrapper(self) -> str:
        return self.option.setting("wrapper", WRAPPER)

    def limit(self) -> int | None:
        return max_cycles(self.option.run.get("max_cycles"))

    # The single F2 serves the whole machine: refuse anything that is not a final tier or an explicit opt-in.
    def check(self) -> str:
        if "MERLIN_LOOP_WORKSPACE" in os.environ:
            if os.getenv("MERLIN_FINAL") != "1" or os.getenv("MERLIN_FROZEN_EVALUATION") != "1":
                raise EngineUnavailable("FireSim requires a frozen compiler outside the authoring loop")
        elif os.environ.get("MERLIN_FINAL") != "1" and os.environ.get(ALLOW_ENV) != "1":
            raise EngineUnavailable(
                f"firesim runs only in final grader tiers (MERLIN_FINAL=1) or with {ALLOW_ENV}=1: the machine has one "
                "F2 and a job holds it for minutes"
            )
        wrapper = self.which(self.wrapper)
        if wrapper is None:
            raise ToolsMissing(f"no {self.wrapper} on PATH: provide the wrapper command that runs an ELF on the FPGA")
        if self._aws_problem is False:
            self._aws_problem = self._aws_check()
        if self._aws_problem:
            raise ToolsMissing(f"firesim: {self._aws_problem}")
        self.option.pins()  # the host's settings must be there before a job holds the FPGA
        self.option.setting("results")
        return wrapper

    def command(self, tools, elf: Path, *, isa: str | None = None) -> list[str]:
        wrapper = self.check()
        name = portable_name(elf.stem, replacement="")[:48] or "merlin"
        return [wrapper, "-n", name, *_limit_args(self.limit()), str(elf)]

    def execute(self, tools, jobs: list[Job], timeout_s: float) -> None:
        for first in range(0, len(jobs), self.batch):
            self._submit(jobs[first : first + self.batch], timeout_s)

    def _submit(self, jobs: list[Job], timeout_s: float) -> None:
        wrapper = self.check()
        name, limit = label(jobs), self.limit()
        argv = [wrapper, "-n", name, *_limit_args(limit), *(str(j.elf.resolve()) for j in jobs)]
        log = jobs[0].dest / f"{self.wrapper}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        run = self.submitter(argv, max(timeout_s, MIN_WAIT_S), log)
        tail = " | ".join(line.strip() for line in run.stdout.strip().splitlines()[-3:])
        if run.returncode in BUSY:
            raise FpgaBusy(f"the F2 is busy ({self.wrapper} exit {run.returncode}): {tail}; check with fpga-status")
        if run.returncode != 0:
            raise EngineUnavailable(f"{self.wrapper} exit {run.returncode}: {tail}")
        uploads = uploads_from(run.stdout)
        files = {id(j): uploads.get(str(j.elf.resolve())) for j in jobs}
        if not all(files.values()):
            raise EngineUnavailable(f"{self.wrapper} printed no upload for some ELFs: {tail}")
        command = _word(run.stdout, "SSM cmd:")
        status = _word(run.stdout, ">> run:")
        prefix, keys, slots = self._results(run, list(files.values()))
        if not prefix or len(slots) < len(jobs):
            raise EngineUnavailable(
                f"FireSim command {command} ended {status}; results for {len(slots)}/{len(jobs)} ELFs "
                f"under {prefix or 'no results prefix'}: {tail}"
            )
        fired = watchdog_fired(self.s3, prefix, keys, run.started)
        mismatches = []
        for position, job in enumerate(jobs):
            slot = slots[files[id(job)]]
            uartlog = self.s3.read(slot.url + "uartlog")
            summary = self.s3.read(slot.url + "HW_CFG_SUMMARY") if slot.url + "HW_CFG_SUMMARY" in keys else ""
            header = (f"# {' '.join(argv)}\n# job {name}, SSM command {command}, run {status}, "
                      f"{run.seconds:.0f}s end to end\n# uartlog {slot.url}uartlog\n")  # fmt: skip
            (job.dest / f"{self.name}.log").write_text(header + uartlog)
            (job.dest / f"{self.name}.hardware").write_text(summary)
            (job.dest / f"{self.name}.slot").write_text(slot.script)
            (job.dest / f"{self.name}.uploads").write_text(
                "".join(f">> upload {line}\n" for line in _values(run.stdout, ">> upload "))
            )
            outcome = job.outcome
            outcome.passed, outcome.cycles, outcome.detail = interpret(uartlog, watchdog=fired, limit=limit)
            found = reported(uartlog, summary)
            self.last_reported = found
            remote = self.option.pins()
            mismatches += [
                f"{k}: pinned {v!r}, reported {found.get(k)!r}" for k, v in remote.items() if not same(found.get(k, self._missing_pin_default(v)), v)
            ]
            outcome.profile.update({
                "job": name, "s3_prefix": prefix, "uartlog": f"{slot.url}uartlog", "ssm_command": command,
                "position": position, "max_cycles": limit, "wall_s": run.seconds, **found,
                **measurements(uartlog),
            })  # fmt: skip
        if mismatches and not any(job.unpinned for job in jobs):
            for job in jobs:
                job.outcome.profile["pinned"] = False
            differs = "; ".join(sorted(set(mismatches)))
            raise PinMismatch(f"FireSim platform differs from {self.option.where}: {differs}")
        for job in jobs:
            job.outcome.profile["pinned"] = not mismatches

    def _results(self, run: Submission, files: list[str]) -> tuple[str | None, list[str], dict[str, Slot]]:
        """The run's results prefix (as printed, else the first one created since submission), its objects, slots."""
        candidates = []
        for row in _values(run.stdout, "results -> "):
            root, marker, suffix = row.split()[0].partition("/firesim-runs/")
            run_id, slash, _ = suffix.partition("/")
            if marker and slash and root.startswith("s3://") and run_id:
                candidates = [f"{root}{marker}{run_id}/"]
        if not candidates:
            root = self.option.setting("results", "")
            stamp = run.started.strftime("%Y%m%dT%H%M%SZ")
            candidates = sorted(p for p in self.s3.prefixes(root) if p.rstrip("/").rsplit("/", 1)[-1] >= stamp) if root else []
        for prefix in candidates:
            keys = self.s3.list(prefix)
            slots = locate(self.s3, prefix, files, keys)
            if slots:
                return prefix, keys, slots
        return (candidates[0] if candidates else None), [], {}

    def check_remote(self, remote: dict[str, Any]) -> list[str]:
        """Nothing to compare before a run: the platform reports its identifiers in each run's results,
        which ``_submit`` compares with the pin."""
        return []

    def _missing_pin_default(self, expected):
        return None if self.option.run.get("require_reported_identity") else expected

    def engine_build(self) -> dict[str, Any]:
        """The identifiers a verdict's engine build carries for this engine: the pin and what the last run reported."""
        remote = self.option.pins()
        pinned = all(same(self.last_reported.get(k, self._missing_pin_default(v)), v) for k, v in remote.items())
        return {"pinned": pinned, "sources": list(self.option.sources), "remote": remote,
                "reported": dict(self.last_reported)}  # fmt: skip
