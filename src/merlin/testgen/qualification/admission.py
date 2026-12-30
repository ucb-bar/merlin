"""Apply the repository's declarative admission checks without running its compiler."""

from collections import Counter
from dataclasses import dataclass

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.oot.repository import forms, hooks, manifest


@dataclass(frozen=True)
class Admission:
    compiler: manifest.Manifest
    plan: dict
    identity: dict

    @classmethod
    def read(cls, repo, design, recipe):
        compiler = manifest.load(repo)
        if compiler.target != design.name or compiler.input not in hooks.PLACED_INPUTS:
            raise ValueError(f"expected a placed-input compiler for {design.name}")
        controls = hooks.load(repo, compiler)
        problems = [f"{code}: {message}" for code, message in controls.problems]
        if problems:
            raise hooks.HookRefusal(problems)
        problems = hooks.admit_recipe(controls.schemes, recipe)
        if problems:
            raise hooks.HookRefusal(problems)
        return cls(compiler, controls.plan, {
            "manifest_sha256": sha256_file(repo / manifest.MANIFEST),
            "plan_sha256": canonical_sha256(controls.plan),
            "schemes_sha256": canonical_sha256(controls.schemes),
        })

    def options(self, row):
        refused = row["excluded_forms"] = {}

        def supports(region):
            if forms.supports_region(self.compiler, region):
                return True
            form = forms.required_form(region)
            if (forms.DIRECT_CONVOLUTION in region.get("parameters", {})
                    and forms.DIRECT_CONVOLUTION not in self.compiler.dispatch_schedules):
                row.setdefault("excluded_schedules", {})[region["mapping"]] = [forms.DIRECT_CONVOLUTION]
                if forms.accepts_form(self.compiler.accepts, form):
                    return False
            excluded = refused.setdefault(region["mapping"], [])
            if form not in excluded:
                excluded.append(form)
            return False

        return {"plan": self.plan, "tile_mappings": self.compiler.tile_mappings,
                "structured": self.compiler.structured_dispatches, "supports_region": supports}

    def check(self, rows):
        refused = hooks.refused_forms(self.compiler, rows)
        if refused:
            raise ValueError(f"repository refused final dispatch forms {refused}")


def _lane_refusals(design, mapping_name, path):
    """Explain unmatched lanes with the same recognizer and numerical checks as discovery."""
    from xdsl.dialects.linalg.ops import GenericOp

    from merlin.compiler.discovery.elementwise import computation
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import InterfaceError
    from merlin.compiler.interface.elementwise import complete, mapping, recognize

    if not path.is_file():
        return "compiler uses an inline interface without a saved lane discovery stage"
    function = ir.entry_function(ir.parse(path.read_text()))
    positions = {op: i for i, op in enumerate(function.body.block.ops)}
    messages = []
    for root in positions:
        if not isinstance(root, GenericOp) or len(root.results) != 1 or not root.results[0].uses:
            continue
        try:
            _, _, body = computation(root, positions)
            lane = complete(design, mapping_name, recognize(body.block))
            mapping(design, mapping_name, lane)
            return "recognized lane did not reach placement"
        except InterfaceError as error:
            messages.append(str(error))
    return " | ".join(dict.fromkeys(messages)) or "no candidate lane computation"


def decisions(rows, checked, requests, *, design, out, backend=None, bound=False, required_forms=None,
              required_schedules=None):
    """A different legal dispatch or a failed numerical check cannot satisfy a request."""
    if set(rows) != set(requests):
        raise ValueError("mapping requests must cover exactly the captured programs")
    result = {}
    for name, mappings in requests.items():
        row = rows[name]
        result[name] = {}
        for mapping, required in Counter(mappings).items():
            placed = row.get("placements", {}).get(mapping, 0)
            form = (required_forms or {}).get(name)
            schedule = (required_schedules or {}).get(name)
            matches = [d for d in row.get("dispatches", ()) if d.get("mapping") == mapping
                       and d["unit"] == design.name and (not form or d["form"] == form)
                       and (not schedule or d.get("schedule") == schedule)]
            if name not in checked:
                reason = row.get("refusal", "failed numerical or final interface check")
            elif bound and backend and mapping not in backend.compiler.tile_mappings:
                reason = "bound tile excluded by compiler tile_mappings"
            elif (backend and mapping in design.software.get("elementwise_mappings", {})
                  and ("dispatch_elementwise" not in backend.compiler.accepts
                       or not forms.accepts_mapping(backend.compiler, "dispatch_elementwise", mapping))):
                reason = f"compiler excludes dispatch_elementwise for {mapping}"
            elif schedule and backend and schedule not in backend.compiler.dispatch_schedules:
                reason = f"compiler excludes {schedule}"
            elif (form or schedule) and len(matches) < required:
                expected = " ".join(filter(None, (form, schedule)))
                reason = f"required {expected} on {mapping}, matched {len(matches)} of {required}"
            elif placed >= required:
                reason = None
            elif placed:
                reason = f"only {placed} of {required} required dispatches placed"
            elif mapping in row["candidates"]:
                reason = "legal alternative not selected by placement"
            elif mapping in row.get("excluded_forms", {}):
                reason = f"compiler excludes {row['excluded_forms'][mapping]}"
            elif mapping in design.software.get("elementwise_mappings", {}):
                reason = _lane_refusals(design, mapping, out / row["directory"] / name / "transformed.mlir")
            else:
                reason = "no legal region discovered for this mapping"
            result[name][mapping] = {"placed": reason is None, "reason": reason,
                                     "required": required, "observed": placed}
    return result
