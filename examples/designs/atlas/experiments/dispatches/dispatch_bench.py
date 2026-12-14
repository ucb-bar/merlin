"""Replay Merlin-selected regions on Penguin, preserving only DRAM between launches."""

from collections import Counter
from hashlib import sha256
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from examples.designs.atlas.experiments.compiler.grader import grade
from capsule_io import corpus, programs, layout, samples, tiles, unpack, wire
from merlin.compiler.discovery import discover
from merlin.compiler.placement import place
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import encode_word_stream

work = Path(sys.argv[1]).resolve()
grade.ROOT = Path(os.environ["ATLAS_EXPERIMENT_KIT"]).resolve()
design = load_design(Path("examples/designs/atlas/spec"))
scratch = 0x90200000
seeds = [None, 20261213, 617]


def save(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n")


def execute(images, abi, sample, scratch_size):
    args, outs, right = sample
    inputs = [
        (s["address"], tiles(wire(a), i in right))
        for i, (s, a) in enumerate(zip(abi["inputs"], args, strict=True))
    ]
    outputs = [(s["address"], wire(a, True)) for s, a in zip(abi["outputs"], outs, strict=True)]
    spans = [(addr, len(tiles(a))) for addr, a in outputs]
    base = min(addr for addr, _ in inputs) - 64
    end = (
        max(
            [a + len(b) for a, b in inputs]
            + [a + s for a, s in spans]
            + ([scratch + scratch_size] if scratch_size else [])
        )
        + 64
    )
    frame = bytearray([0xA5]) * (end - base)
    for addr, data in inputs:
        frame[addr - base : addr - base + len(data)] = data
    writable = spans + ([(scratch, scratch_size)] if scratch_size else [])
    reads = [(a, len(b)) for a, b in inputs] + writable
    cycles = instructions = 0
    with TemporaryDirectory() as temp:
        p = Path(temp)
        for image, events in images:
            allowed = np.zeros(len(frame), dtype=bool)
            for name, addr, size in events:
                write = name.startswith("DMA_STORE")
                slots = writable if write else reads
                if size <= 0 or not any(a <= addr and addr + size <= a + s for a, s in slots):
                    raise ValueError(f"out-of-range {name} at {addr:#x}, {size} bytes")
                if write:
                    allowed[addr - base : addr - base + size] = True
            (p / "in").write_bytes(frame)
            subprocess.run(
                [
                    os.environ["MERLIN_PENGUIN_MODEL"],
                    image,
                    "--dram",
                    f"in@{base:#x}",
                    "--dump-dram",
                    f"out@{base:#x}:{len(frame)}",
                    "--json",
                    "sim.json",
                    "--max-cycles",
                    "2000000",
                ],
                check=True,
                cwd=p,
                capture_output=True,
                timeout=60,
            )
            sim = json.loads((p / "sim.json").read_bytes())
            assert sim["stop"] == "halt" and not sim["error"]
            after = (p / "out").read_bytes()
            assert len(after) == len(frame)
            assert not np.any((np.frombuffer(after, np.uint8) != np.frombuffer(frame, np.uint8)) & ~allowed)
            frame = after
            cycles += sim["cycles"]
            instructions += sim["instructions"]
    for (addr, expected), (_, length) in zip(outputs, spans, strict=True):
        actual = unpack(frame[addr - base : addr - base + length], expected)
        assert actual.tobytes() == expected.tobytes(), (addr, np.count_nonzero(actual != expected))
    return cycles, instructions


def run(number):
    case = next(x for x in programs() if x["directory"].endswith(f"/case-{number:03}"))
    folder = corpus() / case["directory"]
    out = work / f"dispatch-{number:03}"
    out.mkdir(exist_ok=True)
    source = folder / "program.mlir"
    text = source.read_text()
    pin = sha256(source.read_bytes()).hexdigest()
    menu = json.loads((folder / "dispatch-search.json").read_bytes())
    pub = samples(case, design)
    abi = layout(*pub)
    save(out / "abi.json", abi)
    save(out / "candidates.json", dict(discover(design, text), input_sha256=pin))
    wanted = 3 if number == 13 else 2
    fused = next(
        a["id"]
        for a in menu["alternatives"]
        if a["unit"] == "atlas"
        and len(a["sites"]) == wanted
        and (number == 13 or a["signature"]["parameters"].get("batch_products") == 2)
    )
    plans = [("split", menu["baseline"], False), ("fused", [fused], False)]
    if number == 13:
        plans.insert(1, ("one-with-vmem", [fused], True))
    rows = {}
    for label, ids, materialize in plans:
        p = out / label
        p.mkdir(exist_ok=True)
        placement = place(
            text,
            [design],
            {"execution": "virtual", "automatic": {"selections": {menu["program_key"]: ids}}},
            virtual_inputs=pub[0],
        )
        selected = [dict(unit=u, region=r, sites=s) for u, r, s in placement.regions]
        assert sum(len(x["sites"]) for x in selected) == wanted and len(selected) == len(ids)
        selection = dict(input_sha256=pin, regions=selected)
        selection["trial_sha256"] = sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
        save(p / "selection.json", selection)
        build = p / "images"
        with TemporaryDirectory() as temp:
            fresh = Path(temp) / "images"
            subprocess.run(
                [
                    sys.executable,
                    work / "oot/tools/compile_dispatches.py",
                    source,
                    out / "abi.json",
                    out / "candidates.json",
                    p / "selection.json",
                    fresh,
                    "--scratch-base",
                    hex(scratch),
                    "--scratch-bytes",
                    "0x20000",
                    *(["--materialize"] if materialize else []),
                ],
                check=True,
            )
            shutil.copytree(fresh, build, dirs_exist_ok=True)
        record = json.loads((build / "launches.json").read_bytes())
        assert record["dispatch_trial_sha256"] == selection["trial_sha256"] and len(
            record["launches"]
        ) == len(selected)
        counts = Counter()
        images = []
        weight_loads = 0
        for launch, region in zip(record["launches"], selected, strict=True):
            image = build / launch["image"]
            data = image.read_bytes()
            assert launch["sha256"] == sha256(data).hexdigest() and launch["sites"] == region["sites"]
            assert data == encode_word_stream(design, (image.parent / "isa.mlir").read_text())
            events = grade.issued_events(design, data, image.parent)
            dma = []
            for event in events:
                name = event["name"].upper().replace(".", "_")
                counts[name] += 1
                if name.startswith(("DMA_LOAD", "DMA_STORE")):
                    args = event["operands"]
                    addr = args["host_address_register"]["value"]
                    size = args["size_register"]["value"]
                    dma.append((name, addr, size))
                    weight_loads += int(name.startswith("DMA_LOAD") and addr == abi["inputs"][1]["address"])
            images.append((image, dma))
        outcomes = [
            execute(images, abi, samples(case, design, seed), record["scratch_bytes"]) for seed in seeds
        ]
        assert len(set(outcomes)) == 1
        rows[label] = dict(
            launches=len(images),
            cycles=outcomes[0][0],
            instructions=outcomes[0][1],
            weight_base_loads=weight_loads,
            scratch_bytes=record["scratch_bytes"],
            opcodes=counts,
            seeds=seeds,
            all_outputs_exact=True,
        )
        save(p / "result.json", rows[label])
        print(number, label, {k: v for k, v in rows[label].items() if k != "opcodes"}, flush=True)
    save(out / "result.json", rows)


if __name__ == "__main__":
    for case in (13, 5):
        run(case)
