"""``merlin oot certify``: compile programs, and keep only binaries that are proved to compute what their source says.

The repository's compiler runs as it is first. If the binary has no proof, it is built again without the compiler's last
pass, then without the last two, and so on. The first version with a proof is kept, together with the reason why each
earlier one was not. A program that no version compiles with a proof is refused. So a wrong pass, or one that the check
cannot follow, costs speed and not correctness.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from merlin.oot.grading import command_checks
from merlin.oot.grading.pass_checks import versions
from merlin.oot.grading.probe import _jail, _run, draw, eval_seed
from merlin.oot.grading.rtlchecks import SpecMissing, build
from merlin.oot.grading.run import Tools, default_out
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load


@dataclass
class Certified:
    program: str
    tried: list[dict] = field(default_factory=list)  # each version's passes and the verdict on its binary
    kept: str | None = None  # the folder of the version with a proof

    @property
    def status(self):
        return "refused" if self.kept is None else "as compiled" if len(self.tried) == 1 else "with fewer passes"


def certify(repo, programs, design, seed, out, *, tools, timeout_s=300.0, jail=None):
    env, built = tools.compile_env(), {}

    def ready(names, directory):
        """Build a version of the compiler once: (manifest, plan, why it does not build)."""
        if len(names) not in built:
            manifest = load(directory)
            error = _run(manifest.build, directory, {}, timeout_s * 4, jail, env) if manifest.build else None
            built[len(names)] = manifest, resolve(directory), error
        return built[len(names)]

    found, compilers = [], versions(repo, out / "compilers")[::-1]
    for index, program in enumerate(programs):
        found.append(result := Certified(program.name))
        for names, directory in compilers:
            manifest, plan, error = ready(names, directory)
            dest = out / program.name / str(len(names))
            elf = f"build: {error}" if error else build(directory, manifest.compile, plan, program, index, seed, dest,
                                                        tools=tools, timeout_s=timeout_s, jail=jail, env=env)
            if isinstance(elf, str):
                status, detail = "undecided", elf
            else:
                check = command_checks.program_result(design, program.text, elf)
                status, detail = {"pass": "proved", "fail": "wrong", "not_run": "undecided"}[check.status], check.message
            result.tried.append({"passes": names, "status": status, "detail": detail})
            if status == "proved":
                result.kept = str(dest / "compile")
                break
    return found


def main(args) -> int:
    repo = args.repo.resolve()
    design = command_checks.load(load(repo).target, args.design)
    if design is None:
        raise SpecMissing(f"no design spec for target {load(repo).target!r}; pass --design")
    seed = eval_seed(args.seed)
    out = (args.out or default_out("certify", seed)).resolve()
    programs = draw(args.count, seed, kinds=tuple(args.families.split(",")) if args.families else tuple(load(repo).accepts),
                    max_dim=args.max_dim, unit=load(repo).target, manifest=load(repo), design=args.design)
    found = certify(repo, programs, design, seed, out, tools=Tools.find(repo=repo), timeout_s=args.timeout,
                    jail=_jail(()) if args.sandbox else None)
    counts = {status: sum(r.status == status for r in found) for status in ("as compiled", "with fewer passes", "refused")}
    record = {"seed": seed, "counts": counts, "programs": [asdict(r) | {"status": r.status} for r in found]}
    (out / "certified.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    return int(counts["refused"] > 0)


def register(commands) -> None:
    parser = commands.add_parser("certify", help="compile programs and keep only binaries with a proof, leaving passes out if need be")
    parser.add_argument("repo", type=Path)
    parser.add_argument("--design", type=Path, help="the design whose spec describes the commands")
    parser.add_argument("--families", metavar="A,B", help="program families (default: the manifest's)")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-dim", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sandbox", action="store_true", help="compile under codex sandbox ($MERLIN_LOOP_DENY hidden)")
    parser.set_defaults(func=main)
