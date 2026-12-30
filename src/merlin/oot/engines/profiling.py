"""Advisory profiles. Never choose a grading engine or report a qualification verdict."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from merlin.oot.engines import declarations
from merlin.oot.engines.base import ToolsMissing


def execute(argv, *, text=None):
    result = subprocess.run(argv, input=text, text=True, capture_output=True, timeout=300, check=False)
    if result.returncode:
        raise ValueError(f"{argv[0]} exited {result.returncode}: {result.stderr[-1500:]}")
    if text is not None and result.stderr.strip():
        raise ValueError(f"LLVM MCA reported diagnostics: {result.stderr[-1500:]}")
    if text is None and result.stderr:
        sys.stderr.write(result.stderr)
    return result.stdout


def assembly(profile, path, iterations):
    """Preserve all regions and instruction/resource views from LLVM's JSON output."""
    if iterations < 1:
        raise ValueError("iterations must be positive")
    tool = shutil.which("llvm-mca")
    if not tool:
        raise ValueError("llvm-mca must be on PATH")
    text = path.read_text()
    instruments = profile.get("instruments", {})
    pending = set(instruments)
    for line in text.splitlines():
        code, _, comment = line.partition("#")
        if pending and code.strip() and not code.strip().endswith(":"):
            break
        fields = comment.split()
        if fields and fields[0].startswith("LLVM-MCA-"):
            name = fields[0].removeprefix("LLVM-MCA-")
            if name in instruments:
                if code.strip() or len(fields) != 2 or fields[1] not in instruments[name]:
                    raise ValueError(f"invalid scheduling annotation {fields[0]}")
                pending.discard(name)
    if pending:
        raise ValueError(f"missing scheduling annotations before assembly: {sorted(pending)}")
    argv = [
        tool,
        "-json",
        f"-mtriple={profile['triple']}",
        f"-mcpu={profile['cpu']}",
        f"-iterations={iterations}",
    ]
    if profile.get("features"):
        argv.append(f"-mattr={profile['features']}")
    report = json.loads(execute(argv, text=text))
    if report["TargetInfo"]["CPUName"] != profile["cpu"] or not report["CodeRegions"]:
        raise ValueError("no measured regions on the requested CPU")
    for region in report["CodeRegions"]:
        summary = region["SummaryView"]
        if (
            summary["Iterations"] != iterations
            or not region["Instructions"]
            or summary["Instructions"] != len(region["Instructions"]) * iterations
            or summary["TotalCycles"] < 1
        ):
            raise ValueError("incomplete assembly profile")
    return {
        "kind": "static",
        "input_sha256": declarations.sha256(path),
        "tool_sha256": declarations.sha256(Path(tool)),
        "report": report,
    }


def benchmarks(profile, build, case):
    """A trusted benchmark install takes a build directory and prints checked JSON lines."""
    directory = os.environ.get("MERLIN_BENCHMARKS")
    if not directory or not build.is_dir():
        raise ValueError("set MERLIN_BENCHMARKS and pass a simulator build directory")
    root = Path(directory).resolve(strict=True)
    runner = (root / profile["runner"]).resolve(strict=True)
    if not runner.is_relative_to(root) or not runner.is_file():
        raise ValueError("expected a benchmark runner under MERLIN_BENCHMARKS")
    argv = [runner, build.resolve()]
    if case is not None:
        argv.extend(["--case", case])
    records = [json.loads(line) for line in execute(argv).splitlines() if line.strip()]
    if not records:
        raise ValueError("empty benchmark profile")
    for row in records:
        if (
            not isinstance(row, dict)
            or row.get("checked") is not True
            or row.get("model") != profile["model"]
            or not isinstance(row.get("model_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", row["model_sha256"])
            or not isinstance(row.get("workload"), str)
            or not row["workload"].strip()
            or (case is not None and row["workload"] != case)
        ):
            raise ValueError("unchecked or mismatched benchmark profile")
    if len({row["model_sha256"] for row in records}) != 1:
        raise ValueError("benchmark runner mixed simulator builds")
    return {
        "kind": "benchmark",
        "runner_sha256": declarations.sha256(runner),
        "records": records,
    }


def run(args):
    try:
        directory = declarations.sims_dir(args.target)
        option = declarations.option(directory, args.engine)
        if option.target != args.target:
            raise ValueError(f"{option.file} declares a different target")
        profile = option.run.get("profile", {})
        if profile.get("interface") == "llvm-mca":
            if not args.input or args.case is not None:
                raise ValueError("assembly profiling needs --input and accepts no --case")
            result = assembly(profile, args.input, 100 if args.iterations is None else args.iterations)
        elif profile.get("interface") == "jsonl":
            if not args.build or args.iterations is not None:
                raise ValueError("benchmark profiling needs --build and accepts no --iterations")
            result = benchmarks(profile, args.build, args.case)
        else:
            raise ValueError(f"{option.name} has no profiling interface")
        print(
            json.dumps(
                {
                    "target": option.target,
                    "engine": option.name,
                    "advisory": True,
                    **result,
                },
                allow_nan=False,
            )
        )
    except (
        OSError,
        ValueError,
        KeyError,
        ToolsMissing,
        subprocess.TimeoutExpired,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def register(commands):
    parser = commands.add_parser("profile", help="profile a benchmark or assembly region without grading")
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--engine",
        required=True,
        help="an engine with run.profile in the design's sims/",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="assembly for static analysis")
    source.add_argument("--build", type=Path, help="prepared benchmark simulator")
    parser.add_argument("--iterations", type=int, help="repetitions per assembly region (default 100)")
    parser.add_argument("--case", help="run one named benchmark")
    parser.set_defaults(func=run)
