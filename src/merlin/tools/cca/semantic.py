"""Resolve only the operation and mapping controls witnessed on the lifted path."""

from collections import Counter

from merlin.contracts.isa.operands import ELEMENTWISE, operation, references, satisfy


def _observed_case(cases, fields):
    """Require a unique case without inferring absent fields or prior configuration."""
    matches = []
    for case in cases:
        if any(ref[0] != "this" or type(fields.get(ref[1])) is not int for ref in references(case["when"])):
            return None
        if satisfy(case, {(): dict(fields)}):
            matches.append(case)
    return matches[0] if len(matches) == 1 else None


def decode(spec, event):
    name = spec.get("names", {}).get(event["name"], event["name"])
    form = next(
        (
            r
            for r in spec.get("semantics", {}).get("forms", {}).get(name, ())
            if r.get("name") == event.get("form")
        ),
        {},
    )
    if form.get("cases") is not None:
        case = _observed_case(form["cases"], event.get("fields", {}))
        if case is None:
            return name, form, None
        return name, form | case, operation(case) or case.get("identity")
    op = form.get("op")
    if isinstance(op, dict):
        field = op.get("field", [])
        index = event.get("fields", {}).get(field[1]) if len(field) == 2 and field[0] == "this" else None
        names = op.get("names", [])
        op = names[index] if type(index) is int and 0 <= index < len(names) else None
    return name, form, op


def _matches(fields, controls):
    return all(
        fields.get(c["field"]) == c["constant"] if "constant" in c else type(fields.get(c["field"])) is int
        for c in controls
    )


def selections(spec, result, events, sites):
    sem = spec.get("semantics", {})
    from .block_scaled import formats

    launches = formats(spec, result)
    keys = {}
    for e in events:
        if sites[e["pc"]].get("role") != "compute":
            continue
        name, form, op = decode(spec, e)
        fmt, output, operand_format = launches.get(e["seq"], (None, None, None))
        selected = []
        for key, m in sem.get("mappings", {}).items():
            reduction = m.get("reduction")
            policy = sem["reductions"].get(reduction, {})
            if fmt and sem["formats"].get(policy.get("operand"), {}).get("name") != operand_format:
                continue
            roles = tuple(
                s["role"]
                for s in m.get("stages", ())
                if s["instruction"] == name and _matches(e.get("fields", {}), s.get("controls", ()))
            )
            if roles:
                selected.append((key, roles))
        signature = (name, e.get("form"), op, tuple(selected), fmt, output)
        if signature not in keys:
            keys[signature] = [e, 0, form]
        keys[signature][1] += 1
    for (name, form, op, selected, fmt, output), (event, count, model) in keys.items():
        candidates = []
        for key, roles in selected:
            m = sem["mappings"][key]
            candidates.append(
                {
                    "mapping": key,
                    "stages": list(roles),
                    **{
                        field: m.get(field)
                        for field in (
                            "operation",
                            "tile",
                            "indexing",
                            "retained_inputs",
                            "transpose_weights",
                            "weight_slots",
                            "result",
                            "reduction",
                            "operand_storage",
                            "result_storage",
                        )
                    },
                    "policy": sem["reductions"].get(m.get("reduction")),
                    "timing_model": sem.get("timing", {}).get("mappings", {}).get(key),
                }
            )
        yield {
            "command": name,
            "form": form,
            "count": count,
            "first_event": event["seq"],
            "pc": event["pc"],
            "first_fields": event.get("fields", {}),
            "first_operation": op,
            "instruction_semantics": sem.get("instructions", {}).get(name + ("." + form if form else "")),
            "effect": model.get("effect"),
            "mapping_scope": "direct_operand_encoding" if fmt else "instruction_and_stage_controls",
            "operand_format": fmt,
            "observed_readout": output,
            "unique_compatible_mapping": selected[0][0] if len(selected) == 1 else None,
            "possible_mapping_stages": candidates,
            "elementwise_mappings": [
                v
                for v in sem.get("elementwise", {}).values()
                if isinstance(v.get("instruction"), dict) and v["instruction"].get("id") == name
            ],
        }


def vectors(spec, events):
    """Describe logical lane domains, separately from physical VPU issue width."""
    sem = spec.get("semantics", {})
    formats = sem.get("formats", {})
    counts = Counter()
    examples = {}
    for event in events:
        name, form, op = decode(spec, event)
        if op not in ELEMENTWISE and op != "pack_fp8":
            continue
        fields = event.get("fields", {})
        if form.get("cases") is None and not any(
            all(fields.get(k) in values for k, values in c.items()) for c in form.get("covers") or ()
        ):
            continue
        domains = []
        for side in ("reads", "writes"):
            for access in form.get(side) or ():
                if not isinstance(access, dict) or not access.get("format") or access.get("transposed"):
                    continue
                memory = access["memory"]
                bits = formats.get(access["format"], {}).get("bits")
                if not bits or (access.get("at") or [None])[0] != "this":
                    continue
                if form.get("cases") is None and access.get("when") is not True:
                    continue
                field = access["at"][1]
                base = fields.get(field)
                state = sem.get("state", {}).get(memory)
                if type(base) is not int:
                    continue
                if state:
                    reg = next(
                        (
                            r
                            for r in sem["registers"][name]
                            if r["field"] == field and r["register_file"] == memory
                        ),
                        None,
                    )
                    if not reg or not state.get("lanes") or not state.get("rows"):
                        continue
                    row_bits = state["lanes"] * formats[state["format"]]["bits"]
                    if not state.get("wraps") and base + reg["span"] > state["count"]:
                        continue
                    registers = [(base + i) % state["count"] for i in range(reg["span"])]
                    rows = state["rows"] * len(registers)
                else:
                    view = spec.get("local_memories", {}).get(memory, {})
                    row_bits = view.get("row_bytes", 0) * 8
                    registers = None
                    rows = fields.get("rows") if access.get("rows") == ["this", "rows"] else None
                    if type(rows) is not int or rows <= 0 or base < 0 or base + rows > view.get("rows", 0):
                        continue
                if row_bits and row_bits % bits == 0:
                    domains.append(
                        {
                            "access": side,
                            "field": field,
                            "memory": memory,
                            "base": base,
                            "registers": registers,
                            "format": access["format"],
                            "bits": bits,
                            "physical_rows": rows,
                            "lanes_per_row": row_bits // bits,
                            "elements": rows * row_bits // bits,
                        }
                    )
        if {x["access"] for x in domains} != {"reads", "writes"} or len({x["elements"] for x in domains}) != 1:
            continue
        key = name, op, domains[0]["elements"]
        counts[key] += 1
        examples.setdefault(key, {"event": event["seq"], "domains": domains, "fields": fields})
    for (name, op, lanes), count in counts.items():
        rule = next(
            (v for v in sem.get("elementwise", {}).values() if v.get("instruction", {}).get("id") == name), {}
        )
        yield {
            "command": name,
            "operation": op,
            "logical_elements_per_command": lanes,
            "count": count,
            "example": examples[name, op, lanes],
            "scope": "declared_lane_domain",
            "numerics": sem.get("elementwise_rules", {}).get(rule.get("semantics")),
        }


class Lifetimes:
    """Peak overlapping producer-to-last-observed-use row versions, in issue order."""

    def __init__(self):
        self.last = {}
        self.delta = Counter()
        self.reads = Counter()
        self.examples = []
        self.ends = Counter()
        self.parts = {}

    def split(self, row):
        """Several writer intervals may occupy one physical row at the same time."""
        self.parts.setdefault(row, [])

    def _count(self, memory, first, last):
        self.delta[memory, first] += 1
        self.delta[memory, last + 1] -= 1

    def finish(self, key, overwrite):
        if key not in self.last:
            return
        first, last = self.last.pop(key)
        memory, row = key[:2]
        if first == last:
            self.ends[memory] += 1
            return
        if (memory, row) in self.parts:
            self.parts[memory, row].append((first, last))
        else:
            self._count(memory, first, last)
        self.reads[memory] += 1
        if len(self.examples) < 16:
            if (
                self.examples
                and (item := self.examples[-1])["memory"] == memory
                and item["rows"][1] == row
                and (item["producer"], item["last_read"], item["overwritten_by"]) == (first, last, overwrite)
            ):
                item["rows"][1] += 1
            else:
                self.examples.append(
                    {
                        "memory": memory,
                        "rows": [row, row + 1],
                        "producer": first,
                        "last_read": last,
                        "overwritten_by": overwrite,
                    }
                )

    def clear(self):
        for key in list(self.last):
            self.finish(key, None)
        for (memory, _), intervals in self.parts.items():
            if not intervals:
                continue
            intervals.sort()
            first, last = intervals[0]
            for a, b in intervals[1:]:
                if a > last:
                    self._count(memory, first, last)
                    first = a
                last = max(last, b)
            self._count(memory, first, last)
        self.parts.clear()

    def report(self):
        self.clear()
        active, peak = Counter(), Counter()
        for (memory, event), change in sorted(self.delta.items()):
            active[memory] += change
            peak[memory] = max(active[memory], peak[memory])
        return {
            "scope": "observed complete reads, inclusive issue intervals",
            "row_versions_read": dict(self.reads),
            "without_resolved_use": dict(self.ends),
            "peak_live_rows": dict(peak),
            "examples": self.examples,
        }
