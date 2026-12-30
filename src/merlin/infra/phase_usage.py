"""Per-child CPU and elapsed time for parallel grading on Linux.

Process-wide RUSAGE_CHILDREN deltas mix concurrent compiles. Collect usage at the
same wait that reaps the specific child. Commands and process groups stay intact.
"""

import json
import os
import subprocess
import time
from pathlib import Path

LOG_ENV = "MERLIN_PHASE_LOG"


class _MeasuredChild(subprocess.Popen):
    """POSIX Popen wait hook. A poll that finds no exit produces no record."""

    def __init__(self, *args, phase, **kwargs):
        self.phase = phase
        self.started = time.monotonic()
        super().__init__(*args, **kwargs)

    def _try_wait(self, wait_flags):
        try:
            pid, status, usage = os.wait4(self.pid, wait_flags)
        except ChildProcessError:
            return super()._try_wait(wait_flags)
        if pid:
            row = dict(
                phase=self.phase,
                pid=pid,
                round=os.getenv("MERLIN_LOOP_ROUND"),
                tier=os.getenv("MERLIN_PROGRESS_TIER"),
                ended=time.time(),
                elapsed_s=time.monotonic() - self.started,
                user_s=usage.ru_utime,
                system_s=usage.ru_stime,
                exit_code=os.waitstatus_to_exitcode(status),
            )
            try:
                with Path(os.environ[LOG_ENV]).open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
            except (KeyError, OSError):
                pass  # Missing telemetry must never change a compiler verdict.
        return pid, status


def enabled():
    return (
        bool(os.getenv(LOG_ENV))
        and hasattr(os, "wait4")
        and hasattr(subprocess.Popen, "_try_wait")
    )


def launch(phase, command, **kwargs):
    if enabled():
        return _MeasuredChild(command, phase=phase, **kwargs)
    return subprocess.Popen(command, **kwargs)


def run(phase, command, *, check=False, timeout=None, **kwargs):
    """Capture both channels, preserving failure and timeout handling."""
    if not enabled():
        return subprocess.run(
            command, capture_output=True, check=check, timeout=timeout, **kwargs
        )
    with launch(
        phase, command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        result = subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)
        if check:
            result.check_returncode()
        return result
