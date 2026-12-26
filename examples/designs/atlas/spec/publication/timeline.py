"""Join retained simulator stage intervals to the same checked native image."""

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from merlin.common.digest import is_sha256, sha256_bytes, sha256_file

from .image import _bytes


def _need(ok, what="Kanata trace"):
    if not ok:
        raise ValueError(f"Atlas timing mismatch in {what}")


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
    """Re-evaluate the retained two-product Penguin harness, including gaps and guards."""
    import numpy as np

    from merlin.contracts.dialects.virtual import tile_product

    nodes, buffers = lifted["compiler"]["graph_nodes"], lifted["program"]["buffers"]
    width, sample = case["width"], case["sample"]
    _need(sample in (0, 1) and 32 <= width <= 1024 and width % 32 == 0, "sample and width")
    ids = [node["id"] for node in nodes]
    _need(len(nodes) == len(buffers) == 6 and set(buffers) == set(ids), "graph storage")

    def check(i, op, shape, args, dtype, policy, maps, attrs):
        node = nodes[i]
        records = [
            {"loop_rank": rank, "coefficients": np.eye(rank, dtype=int)[axes].tolist(), "offsets": [0, 0]}
            for rank, axes in maps
        ]
        _need(
            node["op"] == op and node["inputs"] == [ids[k] for k in args] and node["attrs"] == attrs
            and node["type"] == {"shape": list(shape), "dtype": dtype, "numerical_policy": policy}
            and node["effect"] == ("input" if op == "input" else "pure") and node["index_maps"] == records,
            "numerical contract",
        )

    shapes = [(32, 32), (width, 32), (32, width)]
    for i, shape in enumerate(shapes):
        check(i, "input", shape, [], "fp8_e4m3", "raw-bit-pattern", [],
              {"input_domain": "finite-normal-e4m3-or-positive-zero"})
    maps = [(3, [0, 2]), (3, [1, 2]), (3, [0, 1])]
    for i, n, args in [(3, width, [0, 1]), (5, 32, [4, 2])]:
        check(i, "matmul", (32, n), args, "bf16", "mxu0-e4m3-ordered-bf16-finite-v1", maps, {})
    check(4, "pack_fp8", (32, width), [3], "fp8_e4m3", "fp8-e4m3-scaled-e8m0-rtl-rne-flush-clamp-0-255-v1",
          [(2, [0, 1])] * 2, {"input_domain": "bf16-all-bits-rtl-pack-v1", "scale_code": 127})

    base = 0x90000000  # Penguin --dram and --dump-dram origin for this harness
    size = max(b["address"] + b["bytes"] for b in buffers.values()) - base + 4096
    _need(min(b["address"] for b in buffers.values()) == base and len(raw) == len(dram) == size, "DRAM bounds")
    expected = bytearray([0xa5]) * size

    def place(i, a):
        m, n = a.shape
        # Each 32x32 BF16 tile is stored as two consecutive 32x16 half tiles.
        tile = a.reshape(m // 32, 32, n // 32, a.itemsize, 32 // a.itemsize).transpose(0, 2, 3, 1, 4)
        buf = buffers[ids[i]]
        _need(tile.nbytes == buf["bytes"], "buffer extent")
        off = buf["address"] - base
        expected[off:off + tile.nbytes] = tile.tobytes()
        return a

    def inputs(i, m, n):
        x = np.arange(m * n)
        return place(i, np.where((x + x // n + sample) % 7, 0x20, 0).astype("u1").reshape(m, n))

    def dot(i, a, w):
        out = tile_product(a.tobytes(), w.tobytes(), 32, len(w), a.shape[1], True)
        return place(i, np.frombuffer(out, "<u2").reshape(32, len(w)))

    a, w, w2 = (inputs(i, *shape) for i, shape in enumerate(shapes))
    _need(raw == expected, "sample bytes or input guards")
    hidden = dot(3, a, w).astype("i4")
    # Unity scale and positive normal values. Drop four fraction bits with ties to even.
    codes = np.rint(hidden / 16).astype("i4") - ((127 - 7) << 3)
    _need(np.all((8 <= codes) & (codes <= 119)), "normal E4M3 pack domain")
    dot(5, place(4, codes.astype("u1")), w2)
    _need(expected == dram and case["numerically_exact"] is True
          and case["mismatching_bytes"] == dict.fromkeys(ids, 0), "independent connected output or guards")
    return {"input_sha256": sha256_bytes(raw), "dram_sha256": sha256_bytes(dram),
            "reference": "MXU0 per-step FP8/BF16, unity normal pack, all DRAM bytes", "checked_bytes": size}


def atlas_timing(lifted, run_dir):
    """Reconcile an evaluator-supplied connected-graph Penguin run, without re-execution."""
    run = Path(run_dir).resolve(strict=True)
    timing, trace = (_bytes(run, name) for name in ("timing.json", "trace.log"))
    results = _bytes(run.parent.parent, "results.json")
    t, receipts = json.loads(timing), json.loads(results)
    c, status = lifted.get("compiler", {}), lifted["status"]
    image = run.parent / "compiled/program.bin"
    digest = sha256_file(image)
    _need(
        c.get("scope") == "atlas_timed_physical_image"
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
        and t["hardware"] == "atlas"
        and t["numerics"] == "rtl"
        and t["tile"] == 32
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
        if name in ("DMA_LOAD_ANY", "DMA_STORE_ANY"):
            read = name == "DMA_LOAD_ANY"
            effect = event["effects"]
            ((lo, hi),) = (event["reads"] if read else effect["host_writes"])["ranges"]
            (region,) = effect["local_writes" if read else "local_reads"]
            transfers.append(
                {
                    "op": "load" if read else "store",
                    "mem": "dram",
                    "addr": lo,
                    "bytes": hi - lo,
                    "vmem": region["rows"][0] * region["columns"],
                    "cycle": issue,
                }
            )
            (interval,) = stage[f"DmaChannel({channel})"]
            _need(channel not in pending and interval[0] == end, "DMA occupancy")
            pending[channel] = interval
            intervals.append((seq, interval))
        elif name == "DMA_WAIT_ANY":
            _need(channel in pending and pending.pop(channel)[1] <= issue, "DMA completion")
        if name.startswith("VMATPUSH_W_"):
            slot = event["fields"]["weight_slot"]
            (write,) = stage["wbuf write"]
            pushes[name.rsplit("_", 1)[1], slot] = seq, write
        if name.startswith("VMATMUL"):
            key = name.rsplit("_", 1)[1], event["fields"]["weight_slot"]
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
        "scope": "saved Penguin stage intervals, model cycles",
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
