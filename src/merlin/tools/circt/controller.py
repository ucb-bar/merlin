"""Isolated ready/valid controller simulation for trusted evaluator RTL."""

import json
import re
import subprocess
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json


def _pin(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError("expected a simple hardware identifier")
    return name


def _harness(pins, module=None, period=0, ready_period=1):
    """Return at most one credit per observed nonempty queue on each service tick."""
    if type(ready_period) is not int or not 1 <= ready_period <= 1_000_000:
        raise ValueError("invalid output ready period")
    service, empty, samples = [], ["true"], []
    if period:
        if type(period) is not int or not 1 <= period <= 1_000_000 or not pins.get("completions"):
            raise ValueError("service requires a bounded period and declared occupancy counters")
        if len(set(pins["completions"].values())) != len(pins["completions"]):
            raise ValueError("a queue cannot drive two completion ports")
        for port, counter in pins["completions"].items():
            port = _pin(port)
            occupancy = f"m.rootp->{_pin(module)}__DOT__{_pin(counter)}"
            samples.append(f" << ' ' << uint64_t({occupancy})")
            empty.append(f"!{occupancy}")
            service.append(f"m.{port} = t >= 3 && (t - 3) % {period} == 0 && {occupancy} != 0;")
            service.append(f'if (m.{port}) std::cerr << t << " {port} " << uint64_t({occupancy}) << std::endl;')
    clk, reset, busy, src, dst = (_pin(pins[k]) for k in ("clock", "reset", "busy", "input", "output"))
    ports = [_pin(pins["selector"][0]), *map(_pin, pins["payload"].values())]
    drive = " ".join(f"m.{src}_{port} = data[{i}];" for i, port in enumerate(ports))
    read = "".join(f" << ' ' << uint64_t(m.{dst}_{port})" for port in ports)
    return f'''#include "Vcontroller.h"
#include "Vcontroller___024root.h"
#include <iostream>
#include <fstream>
#include <cstdint>
int main(int argc, char **argv) {{
    Verilated::commandArgs(argc, argv);
    Vcontroller m;
    std::ofstream trace("handshakes.txt");
    uint64_t data[{len(ports)}] = {{}};
    unsigned n, limit, accepted = 0, quiet = 0;
    bool data_valid = false;
    if (!(std::cin >> n >> limit)) return 2;
    for (unsigned t = 0; t < limit; ++t) {{
        m.{reset} = t < 3;
        m.{dst}_ready = t % {ready_period} == 0;
        m.{src}_valid = t >= 3 && accepted < n;
        if (m.{src}_valid && !data_valid) {{
            for (auto &x : data) if (!(std::cin >> x)) return 3;
            data_valid = true;
        }}
        {drive}
        {" ".join(service)}
        m.{clk} = 0;
        m.eval();
        if (!m.{reset})
            trace << t << ' ' << int(m.{src}_valid) << ' ' << int(m.{src}_ready)
                  << ' ' << int(m.{dst}_valid) << ' ' << int(m.{dst}_ready)
                  << ' ' << int(m.{busy}){"".join(samples)} << std::endl;
        if (m.{dst}_valid && m.{dst}_ready && !m.{reset})
            std::cout << t{read} << std::endl;
        if (m.{src}_valid && m.{src}_ready) {{
            ++accepted;
            data_valid = false;
        }}
        if (accepted == n && !m.{src}_valid && !m.{busy} && !m.{dst}_valid && {" && ".join(empty)}) {{
            if (++quiet == 4) return 0;
        }} else quiet = 0;
        m.{clk} = 1;
        m.eval();
    }}
    return 4;
}}
'''


def _inputs(lift, pins):
    status = lift["status"]
    if (status["reason"] != "returned from the entry" or status["assumptions"] or status["truncated"]
            or status.get("skipped_calls") or status.get("external_calls")
            or not lift["events"] or len(lift["events"]) != status["commands"]):
        raise ValueError("controller replay requires a complete, unconditional command stream")
    _, low, width = pins["selector"]
    if type(low) is not int or type(width) is not int or not 0 <= low < low + width <= 64:
        raise ValueError("invalid selector slice")
    sites = {site["pc"]: int(site["word"], 16) for site in lift["sites"]}
    if len(sites) != len(lift["sites"]):
        raise ValueError("ambiguous input instruction site")
    rows = []
    for event in lift["events"]:
        args = event["operands"]
        if set(args) != set(pins["payload"]) or any(type(a["value"]) is not int or a.get("relative") for a in args.values()):
            raise ValueError("controller replay requires all declared input payloads")
        values = [args[k]["value"] for k in pins["payload"]]
        if any(not 0 <= v < 1 << 64 for v in values):
            raise ValueError("controller payload exceeds 64 bits")
        rows.append([(sites[event["pc"]] >> low) & ((1 << width) - 1), *values])
    return rows


def _simulate(args, pins, rows, harness_text):
    if args.module not in pins["modules"] or not 8 <= args.cycles <= 1_000_000:
        raise ValueError("undeclared controller or invalid cycle limit")
    top = _pin(args.module)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        rtl = work / "rtl"
        rtl.mkdir()
        from merlin.tools.circt.lower import FIRTOOL_ARGS

        # Re-lower the operator's pinned FIRRTL, never RTL named by a candidate.
        hw = work / "controller.hw.mlir"
        subprocess.run([args.firtool, args.fir.resolve(), *FIRTOOL_ARGS, "-o", hw],
                       cwd=work, check=True, timeout=120, stderr=subprocess.PIPE)
        subprocess.run([args.firtool, hw, "--format=mlir", "--split-verilog", "-o", rtl],
                       cwd=work, check=True, timeout=120)
        harness = work / "stream.cpp"
        harness.write_text(harness_text)
        with (args.out / "build.log").open("w") as log:
            subprocess.run([args.verilator, "--cc", "--exe", "--build", "-j", "2", "--x-initial", "0",
                            "--public-flat-rw", "--prefix", "Vcontroller", "--top-module", top, "-DSYNTHESIS", "-Wno-fatal",
                            "-I" + str(rtl), rtl / (top + ".sv"), harness],
                           cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
        return run_controller(work / "obj_dir/Vcontroller", pins, rows, args.cycles, args.out)


def run_controller(executable, pins, rows, cycles, out):
    """Replay an input stream with fresh controller and queue state on each invocation."""
    if not rows or type(cycles) is not int or not 8 <= cycles <= 1_000_000:
        raise ValueError("expected controller input words and a bounded cycle limit")
    executable = Path(executable).resolve(strict=True)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        data = "\n".join(" ".join(map(str, row)) for row in rows)
        proc = subprocess.run([executable], input=f"{len(rows)} {cycles}\n{data}\n",
                              cwd=work, text=True, capture_output=True, timeout=30)
        if proc.returncode or not proc.stdout.strip():
            raise ValueError("controller failed to drain or emitted no commands under selected service policy")
        credits = []
        for line in proc.stderr.splitlines():
            tick, port, count = line.split()
            if port not in pins.get("completions", {}) or int(count) < 1:
                raise ValueError("unrecognized completion or empty queue")
            credits.append(dict(tick=int(tick), port=port, occupancy=int(count)))
        copyfile(work / "handshakes.txt", out / "handshakes.txt")
        return [list(map(int, line.split())) for line in proc.stdout.splitlines()], credits


def stream_identity(rows):
    """Timing can change arbitration even when every accepted payload is preserved."""
    commands = [row[1:] for row in rows]
    return dict(order_sha256=canonical_sha256(commands), multiset_sha256=canonical_sha256(sorted(commands)))


def projection(module, digest, commands, raw, pressure, period, ready_period, credits):
    """Build the issue-level CCA artifact and all its derived storage evidence."""
    from merlin.tools.cca.schedule import storage_history
    from merlin.tools.cca.stages import _attrs

    history = storage_history(commands)
    unknown = sum(bool(e["effects"].get("unknown") or e["effects"].get("copy_unknown")
                       or e.get("writes", {}).get("unbounded") or e.get("reads", {}).get("unbounded"))
                  for e in commands)
    stream = stream_identity(raw)
    coverage = _attrs(scope="isolated_controller_issue", module=module, source_sha256=digest,
                      service_period=period, ready_period=ready_period, modeled_completions=len(credits),
                      commands=len(commands), unknown_effects=unknown, **stream)
    lines = ["module {", f'  "cca.coverage"() {coverage} : () -> ()']
    for port, metrics in pressure["queues"].items():
        lines.append(f'  "cca.queue_pressure"() {_attrs(port=port, **metrics)} : () -> ()')
    for i, event in enumerate(commands):
        attrs = _attrs(index=i, tick=event["tick"], command=event["command"], role=event["role"],
                       form=event["form"], fields=event["fields"], unknown=event["effects"].get("unknown"))
        lines.append(f'  "cca.issue"() {attrs} : () -> ()')
    for edge in history["local_dependencies"]["examples"]:
        lines.append(f'  "cca.schedule_dependency"() {_attrs(**edge)} : () -> ()')
    return history, unknown, stream, "\n".join([*lines, "}", ""])


def run(args):
    from merlin.tools.cca import api, lifting

    from merlin.tools.circt.configuration import rtl_declaration
    from merlin.tools.circt.pressure import summarize

    _, config = rtl_declaration(args.target.name, args.target)
    pins = config["controller_stream"]
    facts = json.loads((args.facts / "facts.json").read_bytes())
    digest = sha256_file(args.fir)
    if (facts["inputs"]["firrtl"]["sha256"] != digest or config["top"] != facts["top"]
            or config["name"] != facts["design"]):
        raise ValueError("controller source and extracted facts differ")
    target = lifting.load_target(args.target, args.facts, shared_only=True)
    args.out.mkdir(parents=True, exist_ok=False)
    lift = api.lift(elf=args.elf, entry=args.entry, out=args.out, target=args.target, facts=args.facts,
                    html=False, shared_only=True)
    rows = _inputs(lift, pins)
    launches = {loop["event"] for loop in lift.get("hardware_loops", ())}
    if not launches and not any(target.roles.get(e["name"]) == "unsupported" for e in lift["events"]):
        raise ValueError("expected a command stream requiring controller expansion")
    period = getattr(args, "service_period", 0)
    ready_period = getattr(args, "ready_period", 1)
    harness = _harness(pins, args.module, period, ready_period)
    raw, credits = _simulate(args, pins, rows, harness)
    pressure = summarize(args.out / "handshakes.txt", inputs=len(rows), outputs=raw, credits=credits,
                         ports=list(pins["completions"]) if period else [], period=period, ready_period=ready_period)
    write_pretty_json(args.out / "output.json", raw)
    commands = decode(target, pins, raw)
    launch_names = {lift["events"][i]["name"] for i in launches}
    if any(e["role"] == "unsupported" or e["command"] in launch_names for e in commands):
        raise ValueError("selected controller passed through an unexpanded command")
    if (sha256_file(args.fir) != digest or lift["target"]["effect_identity"] != target.effect_identity
            or lift["target"]["spec"]["sha256"] != target.spec["sha256"] or sha256_file(args.elf) != lift["program"]["sha256"]):
        raise ValueError("controller inputs changed during replay")
    history, unknown, stream, text = projection(args.module, digest, commands, raw, pressure,
                                               period, ready_period, credits)
    mlir = args.out / "cca.mlir"
    mlir.write_text(text)
    report = dict(schema="merlin.controller_replay.v1", module=args.module, interface=pins,
                  design_sha256=target.spec["sha256"], input_sha256=canonical_sha256(rows),
                  scope="isolated reset, selector and operands, undeclared inputs zero",
                  output_ready_period=ready_period, stream=stream, pressure=pressure,
                  service={"policy": "periodic_model" if period else "disabled",
                           "period": period, "completions": credits},
                  timing="unmeasured", input_commands=len(rows), outputs=commands,
                  source_sha256=digest, cca_sha256=sha256_file(mlir), **history, unknown_effects=unknown,
                  lift_sha256=sha256_file(args.out / "lifted.json"), cycle_limit=args.cycles,
                  target=target.effect_identity, harness_sha256=canonical_sha256(harness))
    write_pretty_json(args.out / "controller.json", report | {"citation": canonical_sha256(report)})
    print(args.out / "controller.json", len(commands), "controller outputs")
    return 0


def decode(target, pins, rows):
    """Decode internal payloads with the shared binding. Host register indices are absent."""
    from merlin.tools.cca.lifting import _form, _remember, field_of

    _, low, width = pins["selector"]
    events, latest, relative = [], {}, set()
    mask = ((1 << width) - 1) << low
    for tick, code, *values in rows:
        names = {p.name for p in target.patterns if ((p.match ^ (code << low)) & p.mask & mask) == 0}
        if len(names) != 1 or not 0 <= code < 1 << width:
            raise ValueError("controller selector does not uniquely identify a command")
        name, = names
        layout = target.layouts[name]
        payload = dict(zip(pins["payload"], values, strict=True))
        sources = {f["from"] for f in layout.fields}
        sources.update(selector[0] for _, selector in layout.forms if selector is not None)
        if "word" in sources or not (sources | layout.registers.keys()) <= payload.keys():
            raise ValueError("controller output needs unsupported instruction fields")
        form = _form(layout, 0, {k: (v,) for k, v in payload.items()})
        if layout.forms and form is None:
            raise ValueError("controller payload does not match a declared form")
        fields = {f["name"]: field_of(payload[f["from"]], *(f["bits"] or [0, target.machine.xlen]))
                  for f in layout.fields if f["form"] in (None, form)}
        env = target.constants | latest | payload | fields
        event = dict(tick=tick, command=name, role=target.roles[name], selector=code, form=form,
                     operands=payload, fields=fields)
        for key, footprints in (("reads", target.memory_reads), ("writes", target.memory_writes)):
            if name in footprints:
                event[key] = footprints[name].evaluate(env, (1 << (target.host_address_bits or target.machine.xlen)) - 1)
        if name in target.effects:
            event["effects"] = target.effects[name].evaluate(env, set(), event.get("reads"), event.get("writes"))
            _remember(target, latest, relative, name, payload | fields, set())
        else:
            event["effects"] = {"unknown": "unmodeled command"}
            latest.clear()
        events.append(event)
    return events
