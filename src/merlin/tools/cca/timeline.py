"""Join retained simulator stage intervals to the same checked native image."""

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from merlin.common.digest import is_sha256, sha256_bytes, sha256_file

from .word_image import _bytes


def _need(ok, what="Kanata trace"):
    if not ok:
        raise ValueError(f"image timing mismatch in {what}")


def _kanata(raw, expected_steps):
    lines = raw.decode().splitlines()
    _need(lines[:2] == ["Kanata\t0004", "C=\t0"])
    now, pcs, stages, active, retired = 0, [], [], {}, set()
    for line in lines[2:]:
        kind, *args = line.split("\t")
        if kind == "C":
            _need(len(args) == 1 and int(args[0]) > 0)
            now += int(args[0])
            continue
        tag, lane, label = args
        i = int(tag)
        if kind == "I":
            _need(i == len(pcs) < expected_steps and tag == lane and label == "0")
            pcs.append(None)
            stages.append(defaultdict(list))
            continue
        _need(0 <= i < len(pcs) and i not in retired)
        key = i, lane, label
        if kind == "L":
            _need(pcs[i] is None and lane == "0" and ":" in label)
            pcs[i] = int(label.split(":", 1)[0])
        elif kind == "S":
            _need(key not in active)
            active[key] = now
        elif kind == "E":
            _need(key in active and active[key] < now)
            stages[i][label].append((active.pop(key), now))
        elif kind == "R":
            _need(lane == tag and label == "0")
            retired.add(i)
        else:
            raise ValueError("unsupported Kanata record")
    _need(not active and len(retired) == len(pcs) == expected_steps and None not in pcs)
    previous = -1
    for stage in stages:
        ((start, end),) = stage["issue"]
        _need(previous < start and end == start + 1)
        previous = start
    return now, pcs, stages


def _connected_memory(lifted, case, raw, dram):
    """Evaluate the declared SSA graph using actual tiled inputs. Check every byte, including gaps."""
    import numpy as np

    from merlin.contracts.dialects.virtual import tile_product

    nodes, buffers = lifted["compiler"]["graph_nodes"], lifted["program"]["buffers"]
    abi = lifted["target"]["spec"]["word_image"]
    tile = abi["tile"]
    ids = [node["id"] for node in nodes]
    _need(len(nodes) == len(buffers) and set(buffers) == set(ids), "graph storage")
    base = min(b["address"] for b in buffers.values())
    end = max(b["address"] + b["bytes"] for b in buffers.values()) - base
    _need(len(raw) == len(dram) > end, "DRAM bounds and guards")
    expected = bytearray(raw)
    computed = {}

    def layout(a):
        m, n = a.shape
        return a.reshape(m // tile, tile, n // tile, a.itemsize, tile // a.itemsize).transpose(0, 2, 3, 1, 4)

    for node in nodes:
        key, op, tensor = node["id"], node["op"], node["type"]
        m, n = tensor["shape"]
        _need(m > 0 and n > 0 and m % tile == n % tile == 0, "whole tile shape")
        buf = buffers[key]
        start = buf["address"] - base
        stop = start + buf["bytes"]
        args = [computed[name] for name in node["inputs"]]
        if op == "input":
            _need(not args and node["effect"] == "input" and not node["index_maps"]
                  and tensor["dtype"] == "fp8_e4m3" and tensor["numerical_policy"] == "raw-bit-pattern"
                  and node["attrs"] == {"input_domain": "finite-normal-e4m3-or-positive-zero"}
                  and stop - start == m*n, "input contract")
            data = np.frombuffer(raw[start:stop], "u1").reshape(m//tile, n//tile, tile, tile)
            a = data.transpose(0, 2, 1, 3).reshape(m, n)
            _need(np.all((a == 0) | (((a & 127) >= 8) & ((a & 127) < 120))), "input guards or E4M3 domain")
            computed[key] = a
            continue
        _need(node["effect"] == "pure", "graph effect")
        if op == "matmul":
            axes, rank = [[0, 2], [1, 2], [0, 1]], 3
            a, w = args
            _need(tensor["dtype"] == "bf16" and tensor["numerical_policy"] == abi["product_policy"]
                  and not node["attrs"] and a.dtype == w.dtype == np.uint8
                  and a.shape[0] == m and w.shape == (n, a.shape[1]), "product contract")
            out = tile_product(a.tobytes(), w.tobytes(), m, n, a.shape[1], True)
            value = np.frombuffer(out, "<u2").reshape(m, n)
        elif op == "pack_fp8":
            axes, rank = [[0, 1]] * 2, 2
            a, = args
            _need(tensor["dtype"] == "fp8_e4m3" and tensor["numerical_policy"] == abi["pack_policy"]
                  and node["attrs"] == {"input_domain": "bf16-all-bits-rtl-pack-v1", "scale_code": 127}
                  and a.dtype == np.uint16 and a.shape == (m, n), "unity pack contract")
            # Round BF16 fraction bits to three, ties to even. Reject exceptional and clipped inputs.
            mag = a.astype("i4") & 0x7fff
            codes = np.rint(mag / 16).astype("i4") - ((127 - 7) << 3)
            _need(np.all((mag == 0) | ((8 <= codes) & (codes <= 119))), "normal E4M3 pack domain")
            value = np.where(mag == 0, 0, codes | ((a >> 8) & 128)).astype("u1")
        else:
            raise ValueError(f"no independent execution rule for {op}")
        _need(node["index_maps"] == [
            {"loop_rank": rank, "coefficients": np.eye(rank, dtype=int)[ax].tolist(), "offsets": [0, 0]}
            for ax in axes], "index maps")
        data = layout(value).tobytes()
        _need(len(data) == buf["bytes"], "buffer extent")
        expected[start:stop] = data
        computed[key] = value

    _need(expected == dram and case["numerically_exact"] is True
          and case["mismatching_bytes"] == dict.fromkeys(ids, 0), "independent connected output or guards")
    return {"input_sha256": sha256_bytes(raw), "dram_sha256": sha256_bytes(dram),
            "reference": "ordered E4M3/BF16 products, unity normal pack, all DRAM bytes", "checked_bytes": len(raw)}


def image_timing(lifted, run_dir):
    """Reconcile an evaluator-supplied connected-graph simulator run, without re-execution."""
    run = Path(run_dir).resolve(strict=True)
    abi = lifted["target"]["spec"]["word_image"]
    timing, trace = (_bytes(run, name) for name in ("timing.json", "trace.log"))
    results = _bytes(run.parent.parent, "results.json")
    t, receipts = json.loads(timing), json.loads(results)
    c, status = lifted.get("compiler", {}), lifted["status"]
    image = run.parent / "compiled/program.bin"
    digest = sha256_file(image)
    _need(
        c.get("scope") == "timed_physical_image"
        and c["contract"]["operation"] == "native_graph"
        and digest == lifted["program"]["sha256"] == c["binary_sha256"]
        and Path(t["program"]).resolve() == image.resolve(),
        "program identity",
    )
    (case,) = (
        x
        for x in receipts["cases"]
        if x["image_sha256"] == digest
        and x["pipeline"] == c["declared_pipeline"]
        and run.name == f"run-{x['sample']}"
    )
    _need(
        is_sha256(receipts["simulator_sha256"])
        and t["hardware"] == abi["namespace"]
        and t["numerics"] == "rtl"
        and t["tile"] == abi["tile"]
        and t["halt"] == status["reason"] == "ecall"
        and t["stop"] == "halt"
        and t["error"] is None
        and t["pc"] == status["pc"] + 1
        and t["instructions"] + 1 == status["steps"]
        and not status["truncated"]
        and not status["assumptions"],
        "execution scope",
    )
    _need(0 < status["steps"] <= 100_000 and 0 < case["dma_requests"] <= 1024, "trace budget")
    cycles, pcs, stages = _kanata(trace, status["steps"])
    _need(case["cycles"] == cycles == t["cycles"] and pcs[0] == 0 and pcs[-1] == status["pc"], "cycles or PC")
    words = c["words"]
    for i, pc in enumerate(pcs):
        _need(0 <= pc < len(words), "PC range")
        control = words[pc]["control"]
        if control["kind"] == "trap":
            _need(i == len(pcs) - 1, "early halt")
        elif "delay_slot_word_index" in control:
            _need(
                i + 2 < len(pcs)
                and pcs[i + 1] == control["delay_slot_word_index"]
                and "target_word_index" in control
                and pcs[i + 2] in (control["target_word_index"], control.get("fallthrough_word_index")),
                "direct transfer",
            )
        elif "delay_slot_for" not in words[pc]:
            _need(i + 1 < len(pcs) and pcs[i + 1] == pc + 1, "sequential PC")
    sites = {s["pc"] for s in lifted["sites"]}
    stream = [(pc, s) for pc, s in zip(pcs, stages) if pc in sites]
    events = lifted["events"]
    _need([pc for pc, _ in stream] == [e["pc"] for e in events], "dynamic command PCs")
    transfers, pending, overlap, examples = [], {}, Counter(), []
    products, pushes, intervals, work = [], {}, [], []
    issues = defaultdict(list)
    for event, (_, stage) in zip(events, stream, strict=True):
        seq, name = event["seq"], event["name"]
        issue, end = stage["issue"][0]
        channel = event["fields"].get("channel")
        if name in (abi["load"], abi["store"]):
            read = name == abi["load"]
            effect = event["effects"]
            ((lo, hi),) = (event["reads"] if read else effect["host_writes"])["ranges"]
            (region,) = effect["local_writes" if read else "local_reads"]
            transfers.append(
                {
                    "op": "load" if read else "store",
                    "mem": "dram",
                    "addr": lo,
                    "bytes": hi - lo,
                    abi["local"]: region["rows"][0] * region["columns"],
                    "cycle": issue,
                }
            )
            (interval,) = stage[f"DmaChannel({channel})"]
            _need(channel not in pending and interval[0] == end, "DMA occupancy")
            pending[channel] = interval
            intervals.append((seq, interval))
        elif name == abi["wait"]:
            if channel in pending:
                _need(pending.pop(channel)[1] <= issue, "DMA completion")
        if name in abi["weight_writes"]:
            slot = event["fields"][abi["slot"]]
            (write,) = stage["wbuf write"]
            pushes[abi["weight_writes"][name], slot] = seq, write
        if name in abi["weight_reads"]:
            key = abi["weight_reads"][name], event["fields"][abi["slot"]]
            _need(key in pushes, "weight producer")
            producer, write = pushes[key]
            (read,) = stage["wbuf read"]
            issues[key[0]].append(issue)
            products.append(
                {
                    "event": seq,
                    "issue": issue,
                    "producer": producer,
                    "weight_write": write,
                    "weight_read": read,
                    "read_minus_write_end": read[0] - write[1],
                }
            )
        for label in ("wbuf write", "mrf write", "compute"):
            work.extend((seq, label, a, b) for a, b in sorted(set(stage.get(label, ()))))
    for producer, (lo, hi) in intervals:
        for seq, label, a, b in work:
            length = min(hi, b) - max(lo, a)
            if length > 0:
                overlap[label] += 1
                if len(examples) < 12:
                    examples.append(
                        {
                            "dma_event": producer,
                            "dma_window": [lo, hi],
                            "event": seq,
                            "stage": label,
                            "stage_window": [a, b],
                            "intersection_cycles": length,
                        }
                    )
    _need(not pending and transfers == t["dma"] and len(transfers) == case["dma_requests"], "DMA replay")
    return {
        "scope": "saved simulator stage intervals, model cycles",
        "cycles": cycles,
        "case": case,
        "image_sha256": digest,
        "simulator_sha256": receipts["simulator_sha256"],
        "trace_sha256": sha256_bytes(trace),
        "timing_sha256": sha256_bytes(timing),
        "results_sha256": sha256_bytes(results),
        **_connected_memory(lifted, case, _bytes(run, "input.bin"), _bytes(run, "dram.bin")),
        "command_count": len(events),
        "dma_count": len(transfers),
        "dma_channel_intersections": dict(overlap),
        "examples": examples,
        "product_issue_gaps_cycles": {
            k: dict(Counter(b - a for a, b in itertools.pairwise(v))) for k, v in issues.items()
        },
        "product_count": len(products),
        "product_examples": products[:8],
    }
