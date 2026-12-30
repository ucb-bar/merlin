"""Account for observed controller handshakes and occupancy before each rising edge."""

from merlin.common.digest import sha256_file


def summarize(path, *, inputs, outputs, credits, ports, period, ready_period):
    """Cross-check the independent output and modeled completion logs against the sampled wires."""
    queues = {port: dict(peak=0, occupied_ticks=0, entry_ticks=0, blocked_output_ticks=0,
                         completions=0, after_last_output=0) for port in ports}
    accepted = issued = returned = busy_ticks = input_wait = output_wait = idle_ready = quiet = 0
    ticks = [row[0] for row in outputs]
    if not ticks or not inputs or bool(ports) != bool(period):
        raise ValueError("missing controller stream or service policy")
    with path.open() as samples:
        tick = 2
        for line in samples:
            t, valid, ready, emit, accept, busy, *levels = map(int, line.split())
            if (t != tick + 1 or any(x not in (0, 1) for x in (valid, ready, emit, accept, busy))
                    or valid != (accepted < inputs) or accept != (t % ready_period == 0)):
                raise ValueError("inconsistent controller handshake sample")
            tick = t
            busy_ticks += busy
            input_wait += valid and not ready
            output_wait += emit and not accept
            idle_ready += accept and not emit
            accepted += valid and ready
            if emit and accept:
                if issued >= len(ticks) or t != ticks[issued]:
                    raise ValueError("controller output without matching accepted transfer")
                issued += 1
            for port, level in zip(ports, levels, strict=True):
                if level < 0:
                    raise ValueError("negative queue occupancy")
                record = queues[port]
                record["peak"] = max(record["peak"], level)
                record["entry_ticks"] += level
                record["occupied_ticks"] += level > 0
                record["blocked_output_ticks"] += level > 0 and emit and not accept
                if level and (t - 3) % period == 0:
                    expected = dict(tick=t, port=port, occupancy=level)
                    if returned >= len(credits) or credits[returned] != expected:
                        raise ValueError("completion inconsistent with sampled occupancy")
                    returned += 1
                    record["completions"] += 1
                    record["after_last_output"] += t > ticks[-1]
            quiet = quiet + 1 if not (valid or emit or busy or any(levels)) else 0
    if (accepted, issued, returned, quiet) != (inputs, len(ticks), len(credits), 4):
        raise ValueError("incomplete handshakes, service or drain")
    return dict(samples_sha256=sha256_file(path), first_tick=3, final_tick=tick, busy_ticks=busy_ticks,
                first_output=ticks[0], last_output=ticks[-1], input_blocked_ticks=input_wait,
                output_blocked_ticks=output_wait, ready_without_output_ticks=idle_ready, queues=queues,
                last_credit=credits[-1]["tick"] if credits else None,
                columns=["tick", "in_valid", "in_ready", "out_valid", "out_ready", "busy", *ports])
