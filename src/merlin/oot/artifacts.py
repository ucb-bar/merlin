"""Portable, ordered snapshots of one compilation. Only the caller supplies roots."""

import json
import shutil
import tempfile
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.runtime import program

STAGES = ("source", "fx", "quantization", "model2mlir", "global", "dispatch", "target",
          "scheduling", "commands", "cca", "isa", "emission", "verification")


def _file(root, name):
    path = (root / name).resolve(strict=True)
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"expected a file inside {root}: {name}")
    return path


def _read(root, name):
    return json.loads(_file(root, name).read_bytes())


def _check(path, digest):
    if not digest or sha256_file(path) != digest:
        raise ValueError(f"digest mismatch for {path.name}")


class Snapshots:
    def __init__(self, root):
        self.root = root
        self.dirs = [root / f"{i:02}-{name}" for i, name in enumerate(STAGES)]
        for directory in self.dirs:
            directory.mkdir()
        self.sources = {}

    def copy(self, stage, root, name, dest=None, digest=None):
        source = _file(root, name)
        path = self.dirs[stage] / (dest or Path(name).name)
        if path.exists() or not path.resolve().is_relative_to(self.dirs[stage]):
            raise ValueError(f"invalid or duplicate snapshot {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        if digest is not None:
            _check(path, digest)
        self.sources[path] = {"source": str(name), "digest_checked": bool(digest)}
        return path

    def frontend(self, source, lower, spec):
        if source:
            capture = spec.get("source", {})
            for name, stage, dest in [
                ("program.py", 0, "model.py"), ("model.py", 0, "model.py"),
                ("source.pt2", 0, "source.pt2"), ("program.pt2", 0, "program.pt2"),
                ("pytorch.fx.py", 1, "graph.py"), ("exported.fx.py", 1, "exported.fx.py"),
                ("annotations.json", 2, "annotations.json"), ("recipe.json", 2, "recipe.json"),
                ("graph.txt", 1, "graph.txt"), ("torchao.fx.py", 2, "quantized.fx.py"),
                ("deployed.fx.py", 2, "deployed.fx.py"), ("quantization.json", 2, "quantization.json"),
                ("model.mlir", 3, "model.mlir"),
            ]:
                if (source / name).is_file():
                    self.copy(stage, source, name, dest, capture.get(name))
        if lower:
            for name, stage, dest, key in [
                ("normalized.mlir", 4, "before.mlir", "normalized"), ("transformed.mlir", 4, "after.mlir", ""),
                ("outlined.mlir", 5, "outlined.mlir", ""),
                ("placement-input.mlir", 5, "placement-input.mlir", ""),
                ("interface.mlir", 5, "dispatches.mlir", "interface"),
                ("program-schedule.mlir", 7, "schedule.mlir", "program_schedule"),
                ("placement.json", 5, "placement.json", ""), ("dispatch-search.json", 5, "dispatch-search.json", ""),
                ("lowering.json", 4, "lowering.json", ""),
            ]:
                if (lower / name).is_file():
                    self.copy(stage, lower, name, dest, spec.get(key, {}).get("sha256"))
            for i, row in enumerate(spec.get("transforms", ())):
                if "stage" in row:
                    self.copy(4, lower, row["stage"], f"passes/{i:03}.mlir", row["output_sha256"])

    def compiler(self, build, record, spec, bound):
        self.copy(6, build, "compile.json", digest=bound.get("compile_record_sha256"))
        for name, stage, dest, expected in [
            ("input.interface.mlir", 5, "dispatches.mlir", bound.get("placed_sha256") or
             spec.get("interface", {}).get("sha256") or record.get("input_sha256")),
            ("input.program-schedule.mlir", 7, "schedule.mlir", spec.get("program_schedule", {}).get("sha256")),
            ("input.placement.json", 5, "placement.json", None),
            ("input.dispatch-search.json", 5, "dispatch-search.json", None),
            ("input.lowering.json", 4, "lowering.json", None),
            ("host.graph.mlir", 5, "host.graph.mlir", bound.get("host_graph_sha256")),
            ("host/host.llvm.mlir", 11, "host.llvm.mlir", None),
            ("pass-provenance.json", 7, "provenance.json", bound.get("pass_provenance_sha256")),
            ("command-schedules.json", 8, "command-schedules.json", bound.get("schedule_receipt_sha256")),
            ("target-schedules.json", 7, "target-schedules.json", None),
            ("dispatch-lowering.json", 7, "dispatch-lowering.json", None),
        ]:
            if (build / name).is_file():
                if (self.dirs[stage] / dest).exists():
                    _check(_file(build, name), sha256_file(self.dirs[stage] / dest))
                else:
                    self.copy(stage, build, name, dest, expected)
        stages = {"commands": (8, "commands.mlir"), "isa": (10, "isa.mlir"), "llvm": (11, "scalar.llvm.mlir")}
        for i, row in enumerate(record["stages"]):
            level = row["level"]
            stage, name = stages.get(level, (6, f"{i:02}-{level}.mlir"))
            self.copy(stage, build, row["ir"], name, bound.get(f"{level}_sha256"))
        # A commands-first backend enters its target pipeline at the first
        # pass input. Only identify this boundary when provenance records it.
        if record["stages"] and record["stages"][0]["level"] == "commands" and (build / "pass-provenance.json").is_file():
            steps = _read(build, "pass-provenance.json")["target_reported"]
            if steps and steps[0]["after"] == "commands":
                pair = record.get("pass_ir", {}).get(steps[0]["pass"])
                if pair:
                    self.copy(6, build, pair["before"], "target.mlir")
        passes = []
        checked = {p["pass"]: p for p in bound.get("passes", ())}
        for index, name in enumerate(record["passes"]):
            step = {"name": name}
            if pair := record.get("pass_ir", {}).get(name):
                for side in ("before", "after"):
                    step[side] = f"passes/{index:03}-{side}.mlir"
                    self.copy(7, build, pair[side], step[side], checked.get(name, {}).get(side + "_sha256"))
            passes.append(step)
        write_pretty_json(self.dirs[7] / "transformations.json", {"passes": passes,
                          "unchanged": record.get("unchanged", {}), "left_out": record.get("left_out", {})})
        if "artifact" in record:
            self.copy(11, build, record["artifact"], "link-input" + Path(record["artifact"]).suffix)

    def declared(self, cca):
        from merlin.common.digest import canonical_sha256

        index = _read(cca, "opportunities.json")
        schedule = _read(cca, "schedule.json")
        citation = index.pop("citation")
        if citation != canonical_sha256(index) or index.get("schedule_sha256") != canonical_sha256(schedule):
            raise ValueError("invalid CCA citation")
        if index["scope"] == "checked_program_schedule":
            _check(_file(self.dirs[5], "dispatches.mlir"), index["placed_sha256"])
            if "commands_sha256" in schedule:
                _check(_file(self.dirs[8], "commands.mlir"), schedule["commands_sha256"])
            if not (self.dirs[7] / "schedule.mlir").exists():
                self.copy(7, cca, "program-schedule.mlir", "schedule.mlir", schedule["program"]["sha256"])
            else:
                _check(self.dirs[7] / "schedule.mlir", schedule["program"]["sha256"])
            for row in index["windows"]:
                for option in ("rolling", "grouped"):
                    if option in row:
                        name = f"dispatch-{row['dispatch']}/{option}.mlir"
                        self.copy(9, cca, name, name, row[option]["schedule_sha256"])
        elif (index.get("scope") != "checked_command_ir"
                or any(schedule[key] != index[key] for key in ("commands_sha256", "target", "contract", "routine"))):
            raise ValueError("inconsistent declared CCA")
        else:
            _check(_file(self.dirs[8], "commands.mlir"), index["commands_sha256"])
        self.copy(9, cca, "cca.mlir", digest=index["cca_sha256"])
        for name in ("schedule.json", "opportunities.json"):
            self.copy(9, cca, name)

    def executed(self, build, digest, numerical):
        """Join a retained invocation to its IR without replaying the binary through CCA."""
        if numerical and "arms" in (report := json.loads(numerical.read_bytes())):
            arm, = [r for r in report["arms"].values() if r["sha256"] == digest]
            if arm["passed"] is not True or arm["output_elements_checked"] < 1:
                raise ValueError("interface verification did not check outputs")
            _check(_file(self.dirs[5], "dispatches.mlir"), arm["interface_sha256"])
            receipt = self.dirs[6] / "compile.json"
            _check(receipt, arm["compile_record_sha256"])
            for row in json.loads(receipt.read_bytes())["stages"]:
                _check(_file(build, row["ir"]), arm["stage_digests"][row["level"]])
            write_pretty_json(self.dirs[12] / "reconciliation.json", {
                "scope": "interface_and_stage_digests", "elf_sha256": digest,
                "numerical_sha256": sha256_file(numerical), "stage_digests": arm["stage_digests"],
                "compile_record_sha256": arm["compile_record_sha256"], "interface_sha256": arm["interface_sha256"],
            })
            return
        if (build / "executed-command-schedule.json").exists():
            name = "executed-command-schedule.json"
            proof = _read(build, name)
            if proof.get("exact_match") is not True or not proof.get("invocations"):
                raise ValueError("missing executed command match")
            _check(_file(self.dirs[8], "commands.mlir"), proof["commands_sha256"])
        else:
            name = "dispatch-commands.json"
            proof = _read(build, name)
            if proof.get("schema") != "merlin.oot.dispatch_commands.v1" or not proof.get("calls"):
                raise ValueError("missing dispatch invocation")
            _check(_file(self.dirs[5], "dispatches.mlir"), proof["interface_sha256"])
            _check(_file(self.dirs[7], "schedule.mlir"), proof["program_schedule_sha256"])
            _check(_file(self.dirs[7], "dispatch-lowering.json"), proof["lowering_sha256"])
            for row in _read(build, "dispatch-lowering.json"):
                _check(_file(self.dirs[11], "scalar.llvm.mlir"), row["device_ir_sha256"])
                _check(_file(self.dirs[5], "host.graph.mlir"), row["host_graph_sha256"])
        if proof["elf_sha256"] != digest:
            raise ValueError("execution refers to another ELF")
        self.copy(12, build, name)

    def verify(self, elf, receipts):
        digest = sha256_file(elf)
        reconciliation = receipts["reconciliation"]
        pair = json.loads(reconciliation.read_bytes()) if reconciliation else {}
        for name, path in receipts.items():
            if path:
                payload = json.loads(path.read_bytes())
                if name == "numerical" and "arms" in payload:
                    _check(path, _read(self.dirs[12], "reconciliation.json")["numerical_sha256"])
                elif name == "numerical" and "checks" in payload:
                    case = pair.get("case")
                    pins = [pair.get(side, {}) for side in ("before", "after")]
                    if (not case or not any(p.get("elf_sha256") == digest and p.get("grade_sha256") == sha256_file(path)
                                            for p in pins)
                            or not any(a["sha256"] == digest and a["run"].endswith(f" {case}") for a in payload["artifacts"])
                            or [c["passed"] for c in payload["checks"] if c["name"] == case] != [True]):
                        raise ValueError("grade does not match the reconciled case and binary")
                elif payload.get("elf_sha256") != digest and not (name == "reconciliation" and any(
                        payload.get(side, {}).get("elf_sha256") == digest for side in ("before", "after"))):
                    raise ValueError(f"{name} does not refer to this executable")
                self.copy(12, path.parent, path.name, f"{name}.json", sha256_file(path))

    def finish(self):
        stages = []
        for directory in self.dirs:
            files = [{"path": str(p.relative_to(self.root)), "sha256": sha256_file(p), **self.sources.get(p, {})}
                     for p in sorted(directory.rglob("*")) if p.is_file()]
            stages.append(dict(stage=directory.name, status="present" if files else "unavailable", files=files))
        write_pretty_json(self.root / "manifest.json", {"schema": "merlin.compilation.v1", "stages": stages})


def export(out, *, build=None, source=None, lower=None, placed=None, cca=None, design=None, elf=None,
           lift=None, numerical=None, timing=None, reconciliation=None):
    """Publish atomically. A digest match binds files and never confers a correctness verdict."""
    out = Path(out).absolute()
    if out.exists():
        raise ValueError(f"choose a fresh artifact directory: {out}")
    if not build and not lower and not (placed and cca):
        raise ValueError("supply a compilation or lowering directory")
    if elf and not build:
        raise ValueError("linked programs require their compile directory")
    if not elf and any((lift, numerical, timing, reconciliation)):
        raise ValueError("execution receipts require their linked executable")
    bound = {}
    if lift:
        lifted = json.loads(lift.read_bytes())
        bound = lifted["compiler"]
        if not bound.get("compile_record_sha256") or bound["binary_sha256"] != lifted["program"]["sha256"]:
            raise ValueError("missing compile or binary binding")
        _check(elf, bound["binary_sha256"])
    spec = _read(lower, "lowering.json") if lower else {}
    if build and (build / "input.lowering.json").is_file():
        saved = _read(build, "input.lowering.json")
        if lower and saved != spec:
            raise ValueError("different lowering receipts")
        spec = saved
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".publication-") as tmp:
        root = Path(tmp) / "compilation"
        root.mkdir()
        snapshots = Snapshots(root)
        snapshots.frontend(source, lower, spec)
        if build:
            record = _read(build, "compile.json")
            snapshots.compiler(build, record, spec, bound)
            if elf or "device_image" in record:
                info = program.publish(snapshots.dirs[11], build / "compile.json", design=design, elf=elf)
                if elf and not lift:
                    snapshots.executed(build, info["elf_sha256"], numerical)
                elif elf and info["elf_sha256"] != bound["binary_sha256"]:
                    raise ValueError("binary changed during publication")
        if placed:
            path = snapshots.dirs[5] / "dispatches.mlir"
            if path.exists():
                _check(placed, sha256_file(path))
            else:
                expected = record.get("input_sha256") if build else None
                if build and (build / "pass-provenance.json").is_file():
                    expected = _read(build, "pass-provenance.json")["input_sha256"]
                snapshots.copy(5, placed.parent, placed.name, path.name, expected)
        if cca:
            snapshots.declared(cca)
        if elf:
            snapshots.verify(elf, dict(numerical=numerical, timing=timing, reconciliation=reconciliation))
            if lift:
                snapshots.copy(12, lift.parent, lift.name, "lifted.json")
        snapshots.finish()
        root.rename(out)
    return out / "manifest.json"
