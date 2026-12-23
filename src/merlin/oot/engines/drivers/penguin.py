"""Penguin's Rust instruction model: raw instructions, JSON status and memory dumps.

The declaration supplies CLI arguments, expected build fields and ``run.outputs``
(``actual``/``expected`` paths relative to the job directory). Goldens are computed
outside the engine. A normal halt alone never counts as numerical success.
This driver accepts raw instruction images, not the ELF harness used by Spike.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from merlin.oot.engines.base import Engine, Job, register


@register
class Penguin(Engine):
    driver = "penguin"

    def command(self, tools, elf: Path, *, isa: str | None = None) -> list[str]:
        return [str(self.option.locate("simulator")), *self.args(elf.resolve())]

    def run_one(self, tools, job: Job, timeout_s: float) -> None:
        outcome = job.outcome
        outcome.passed, outcome.cycles, outcome.detail = False, None, ""
        outcome.profile.clear()
        try:
            if job.elf.read_bytes().startswith(b"\x7fELF"):
                raise ValueError("requires a raw instruction image, not an ELF")
            report = job.dest / self.option.run.get("report", "simulator.json")
            outputs = self.option.run.get("outputs", [])
            if not outputs:
                raise ValueError("run.outputs must name independently generated expected bytes")
            # Snapshot the oracle before executing; never consume an oracle written by the simulator.
            expected = [(job.dest / row["actual"], (job.dest / row["expected"]).read_bytes()) for row in outputs]
            for path in [report, *(p for p, _ in expected)]:
                if path.exists():
                    raise ValueError(f"refusing stale output: {path}")
            if any(not data for _, data in expected):
                raise ValueError("empty golden")
            command = self.command(tools, job.elf, isa=job.isa)
            proc = subprocess.run(command, cwd=job.dest, capture_output=True, text=True, check=False,
                                  timeout=timeout_s, stdin=subprocess.DEVNULL, env=self.env(job))
            (job.dest / f"{self.name}.log").write_text(proc.stdout + proc.stderr)
            if proc.returncode:
                if report.is_file():
                    failure = json.loads(report.read_text())
                    if isinstance(failure, dict) and failure.get("program") == str(job.elf.resolve()) and failure.get("error"):
                        raise ValueError(f"exit {proc.returncode}: {failure['error']}")
                raise ValueError(f"exit {proc.returncode}; see {self.name}.log")
            result = json.loads(report.read_text())
            if not isinstance(result, dict):
                raise TypeError("report must be a JSON object")
            if result.get("program") != str(job.elf.resolve()):
                raise ValueError("report describes another program")
            if result.get("stop") != "halt" or result.get("halt") not in ("ebreak", "ecall") or result.get("error") is not None:
                raise ValueError(f"abnormal stop: {result.get('stop')}/{result.get('halt')}: {result.get('error')}")
            required = self.option.run.get("expected_report", {})
            if not all(key in required for key in ("hardware", "numerics", "tile")):
                raise ValueError("run.expected_report must declare hardware, numerics and tile")
            for key, value in required.items():
                if type(result.get(key)) is not type(value) or result[key] != value:
                    raise ValueError(f"report {key}: expected {value!r}, got {result.get(key)!r}")
            for key in ("cycles", "instructions"):
                if type(result.get(key)) is not int or result[key] <= 0:
                    raise ValueError(f"invalid {key} in report")
            outcome.profile.update({"simulator": result, "fidelity": self.fidelity})
            for path, golden in expected:
                actual = path.read_bytes()
                if actual != golden:
                    differences = sum(a != b for a, b in zip(actual, golden)) + abs(len(actual) - len(golden))
                    raise ValueError(f"{path.name}: {differences} bytes differ (actual {len(actual)}, expected {len(golden)})")
            outcome.passed = True
            outcome.cycles = result["cycles"]
            outcome.detail = f"{sum(len(data) for _, data in expected)} bytes match independent goldens; {self.fidelity} execution"
        except subprocess.TimeoutExpired:
            outcome.profile["timeout_s"] = timeout_s
            outcome.detail = f"{self.name}: timed out after {timeout_s:g}s"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            outcome.detail = f"{self.name}: {exc}"
