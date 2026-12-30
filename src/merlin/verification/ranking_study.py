"""Compile paired pass ablations, replay the same ELFs on model and RTL, and measure simulator cost."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.oot.grading.run import Tools
from merlin.runtime.elf import replay_elf
from merlin.verification.optimization_ranking import analyze


def variants(repo, destination, omit):
    """Make the only difference from the frozen control the omission of one named pass."""
    if not omit or len(set(omit.values())) != len(omit):
        raise ValueError("provide distinct pass omissions")
    for name in omit:
        if not name.isidentifier() or name == "full":
            raise ValueError(f"invalid ablation name {name!r}")
    if repo.resolve() in destination.resolve().parents:
        raise ValueError("write results outside the compiler tree")
    full = destination / "full"
    shutil.copytree(
        repo, full, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc")
    )
    pipeline = Path("dialect/transforms/pipeline.json")
    from merlin.oot.repository.pass_registry import registrations

    original = json.loads((full / pipeline).read_text())
    local = [(path.relative_to(full), row["name"]) for path, row in registrations(full / pipeline)]
    for name, removed in omit.items():
        passes = [p for p in original["passes"] if p["name"] != removed]
        registrations_to_remove = [path for path, label in local if label == removed]
        if len(original["passes"]) - len(passes) + len(registrations_to_remove) != 1:
            raise ValueError(f"expected exactly one pass named {removed}")
        variant = destination / name
        shutil.copytree(full, variant)
        if registrations_to_remove:
            (variant / registrations_to_remove[0]).unlink()
        else:
            write_pretty_json(variant / pipeline, dict(original, passes=passes))
    return ["full", *omit]


def run(config, compiler, out, jobs, cost_cpu):
    study = yaml.safe_load(config.read_text())
    engines, target = study["engines"], study["target"]
    affinity = os.sched_getaffinity(0)
    if cost_cpu not in affinity or jobs < 1:
        raise ValueError(
            "select a permitted CPU for serial timing and positive worker count"
        )
    if len(engines) != len(set(engines)) or len(engines) < 2:
        raise ValueError("select a model and at least one distinct RTL engine")
    if json.loads((compiler / "merlin-oot.json").read_text())["target"] != target:
        raise ValueError("compiler target differs from study")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config, out / "study.yaml")
    arms = variants(compiler, out / "compilers", study["omit"])
    write_pretty_json(
        out / "protocol.json",
        {
            "jobs": jobs,
            "cost_cpu": cost_cpu,
            "affinity": sorted(affinity),
            "compilers": {
                str(p.relative_to(out)): sha256_file(p)
                for p in sorted((out / "compilers").rglob("*"))
                if p.is_file()
            },
        },
    )
    for arm in arms:
        command = [
            sys.executable,
            "-m",
            "merlin.oot",
            "run",
            str(out / "compilers" / arm),
            "--engine",
            engines[0],
            "--count",
            str(study["count"]),
            "--seed",
            str(study["seed"]),
            "--families",
            ",".join(study["families"]),
            "--max-dim",
            str(study["max_dim"]),
            "--jobs",
            str(jobs),
            "--keep",
            "--out",
            str(out / "rank" / arm),
            "--verdict",
        ]
        with (out / f"{arm}.json").open("w") as stream:
            subprocess.run(command, stdout=stream, check=True)
        verdict = json.loads((out / f"{arm}.json").read_text())
        if not verdict["passed"] or len(verdict["programs"]) != study["count"]:
            raise ValueError(f"incomplete compilation for {arm}")
    tools = Tools.find()
    elfs = sorted((out / "rank").glob("*/*/*.elf"))
    if len(elfs) != len(arms) * study["count"]:
        raise ValueError("expected one executable per program")

    def replay(elf):
        directory = out / "replayed" / elf.parent.relative_to(out / "rank")
        replay_elf(
            elf, target, engines, directory, tools=tools, timeout_s=study["timeout_s"]
        )

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(replay, elfs))
    distinct = {}
    for elf in elfs:
        distinct.setdefault(sha256_file(elf), elf)
    order = list(distinct.items())
    random.Random(study["seed"]).shuffle(order)
    try:
        os.sched_setaffinity(0, {cost_cpu})
        for i, (digest, elf) in enumerate(order):
            pair = engines[:2]
            if i % 2:
                pair.reverse()
            replay_elf(
                elf,
                target,
                pair,
                out / "cost" / digest,
                sha256=digest,
                tools=tools,
                timeout_s=study["timeout_s"],
            )
    finally:
        os.sched_setaffinity(0, affinity)
    return analyze(out, control="full", ablations=arms[1:], engines=engines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cost-cpu", type=int, default=min(os.sched_getaffinity(0)))
    run(**vars(parser.parse_args()))
