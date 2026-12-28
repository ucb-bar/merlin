"""CCA for a verified program schedule before invoking an out-of-tree compiler."""

from dataclasses import asdict
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_bytes, sha256_text, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.compiler.schedule import program
from merlin.tools.cca.stages import _attrs, product_ops


def _describe(dispatch, design):
    mapping = design.software["mappings"][dispatch.mapping]
    result = dict(unit=dispatch.unit, mapping=dispatch.mapping, operation=mapping.get("operation"),
                  sites=list(dispatch.sites), route=dispatch.schedule, tile=mapping.get("tile"),
                  inputs=[str(value.type) for value in dispatch.call.operands],
                  outputs=[str(value.type) for value in dispatch.call.results])
    if dispatch.is_elementwise:
        result["elementwise"] = asdict(dispatch.elementwise())
    elif dispatch.is_device_float:
        result["device_float"] = asdict(dispatch.device_float())
    elif dispatch.schedule == "direct_convolution":
        from merlin.tools.cca.mixed import window_contract

        result["contract"] = window_contract(dispatch, None, design)
        result["operation"] = result["contract"]["operation"]
        window = dispatch.window()
        result["indexing"] = dict(image_permutation=window.image_permutation,
                                  weight_permutation=window.weight_permutation,
                                  transpose_output=window.transpose_output)
    return result


def _render(schedule):
    attrs = _attrs(scope=schedule["scope"], source_sha256=schedule["placed_sha256"],
                   program_schedule_sha256=schedule["program"]["sha256"])
    lines = ["module {", f'  "cca.coverage"() {attrs} : () -> ()']
    for i, row in enumerate(schedule["dispatches"]):
        attrs = _attrs(index=i, **{k: row.get(k) for k in
                       ("unit", "mapping", "operation", "route", "tile", "inputs", "outputs", "path")})
        lines.append(f'  "cca.dispatch"() {attrs} : () -> ()')
        if "selected" in row:
            attrs = _attrs(dispatch=i, routine=row["routine"], **row["selected"])
            lines.append(f'  "cca.command_stream"() {attrs} : () -> ()')
        if "commands" in row:
            attrs = _attrs(dispatch=i, routine=row["routine"], **row["commands"]["commands"])
            lines.append(f'  "cca.issue"() {attrs} : () -> ()')
            lines.extend(product_ops(row["commands"]["products"]))
        if "contract" in row:
            attrs = _attrs(dispatch=i, **row["contract"]["window"], **row["indexing"])
            lines.append(f'  "cca.window"() {attrs} : () -> ()')

    def graph(block, scope):
        for value in block["values"]:
            attrs = _attrs(scope=scope, **value)
            lines.append(f'  "cca.lifetime"() {attrs} : () -> ()')
        for i, step in enumerate(block["steps"]):
            for j, branch in enumerate(step.get("branches", ())):
                graph(branch, f"{scope}/{i}/branch{j}")
            if "loop" in step:
                graph(step["loop"], f"{scope}/{i}/body")

    graph(schedule["program"], "entry")
    return "\n".join([*lines, "}", ""])


def _project_commands(record, source, path, design, target, facts, max_events):
    """One pass over the verified command stream across all dispatches, sharing a single budget."""
    from merlin.compiler.lower.checks import check_schedules
    from merlin.compiler.target.common.loops.scf_commands import read_schedules
    from merlin.compiler.target.systolic.dense.products import resolve, routine
    from merlin.compiler.target.systolic.dense.weight_staging import geometry
    from merlin.oot.repository.command_level import verify_products
    from merlin.tools.cca import counted, profitability
    from merlin.tools.cca.lifting import load_target

    binding = load_target(target, facts)
    if not binding.effect_identity or binding.spec["sha256"] != design.sha256:
        raise ValueError("program CCA requires a matching design binding")
    data = path.read_bytes()
    text = data.decode()
    checks = check_schedules(None, text, design)
    verify_products(source, None, None, text, design, report=checks)
    record.update(commands_sha256=sha256_bytes(data), effects=binding.effect_identity)
    routines = read_schedules(text)
    layout = geometry(design)
    for i, row in enumerate(record["dispatches"]):
        name = routine(design, i)
        schedule = routines[name]
        row.update(routine=name, checked=checks[name])
        if "contract" in row and row["contract"]["operation"] == "conv2d":
            from merlin.compiler.lower.device_commands import select
            from .compiler import _profile

            selected = _profile(select(schedule, design), max_events)
            max_events -= sum(selected["commands"].values())
            row.update(command_coverage="checked_window_stream", selected=selected,
                       tensor_roles={arg.name: t["name"] for arg, t in
                                     zip(schedule.args, row["contract"]["tensors"], strict=True)})
            continue
        if schedule.window or schedule.offset is not None or "contract" in row or "elementwise" in row:
            row["command_coverage"] = "logical_dispatch_only"
            continue
        projection = counted._project(schedule, resolve(design), max_events, bank_rows=layout[1] if layout else None)
        max_events -= sum(projection["commands"].values())
        row.update(commands=projection, costs=profitability.issue_costs(schedule, design, binding))


def publish(out, placed, designs, *, schedule=None, probes=True, commands=None, target=None, facts=None):
    """Prove logical connectivity and test bounded proposals. Execution and storage are unobserved."""
    data = Path(placed).read_bytes()
    module = ir.parse(data.decode())
    module.verify()
    outlined.verify(module, designs)
    plan = (program.read(Path(schedule).read_text(), module, verified=True)
            if schedule else program.build(module, verified=True))
    graph = plan.record()
    units = {d.name: d for d in designs}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, transport = [], []
    for i, (step, dispatch) in enumerate(zip(program.dispatch_steps(graph), outlined.dispatches(module), strict=True)):
        if dispatch.function.sym_name.data != step["callee"]:
            raise ValueError("program schedule and dispatch order differ")
        design = units[dispatch.unit]
        rows.append(_describe(dispatch, design) | {"path": step.get("path"), "operation_index": step["operation"]})
        if probes and dispatch.schedule == "direct_convolution":
            from merlin.oot.repository.rolling import compare_transport

            directory = out / f"dispatch-{i}"
            directory.mkdir(exist_ok=True)
            transport.append({"dispatch": i, **compare_transport(dispatch, design, directory)})
    record = {"schema": "merlin.cca_program.v1", "scope": "checked_program_schedule",
              "placed_sha256": sha256_bytes(data), "target": {key: d.sha256 for key, d in units.items()},
              "dispatches": rows, "program": graph, "coverage": "lexical_sites", "physical_storage_checked": False}
    if commands is not None:
        design, = designs
        _project_commands(record, data.decode(), commands, design, target, facts, 100_000)
        for probe in transport:
            dispatch = rows[probe["dispatch"]]
            if "selected" in dispatch:
                probe["checked_command_route"] = {
                    "routine": dispatch["routine"], "contract": dispatch["contract"],
                    "ordered_commands_sha256": dispatch["selected"]["ordered_commands_sha256"],
                }
    mlir = _render(record)
    candidates = program.group_candidates(plan) if probes else None
    if candidates:
        candidates["groups"] = [asdict(g) for g in candidates["groups"]]
    write_pretty_json(out / "schedule.json", record)
    (out / "cca.mlir").write_text(mlir)
    (out / "program-schedule.mlir").write_text(plan.text)
    index = {"schema": "merlin.cca_program_opportunities.v1", "scope": record["scope"],
             "placed_sha256": record["placed_sha256"], "cca_sha256": sha256_text(mlir),
             "schedule_sha256": canonical_sha256(record), "grouping": candidates,
             "windows": transport, "probes_enabled": probes, "timing": "unmeasured"}
    write_pretty_json(out / "opportunities.json", index | {"citation": canonical_sha256(index)})
    return record
