"""Verify a TL100 run's platform, completion, output hashes and complete PMU snapshot."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from merlin.infra.artifacts import file_sha256
from merlin.oot.engines.drivers.firesim import measurements, reported, same


def check(platform: Path, kit: Path, uart: Path, summary: Path, tested_elf_sha256: str):
    profile_path = platform / "platform.json"
    profile = json.loads(profile_path.read_text())
    manifest = json.loads((kit / "manifest.json").read_text())
    pmu = manifest["runner"]["pmu"]
    pins = profile["remote"]
    profile_digest = file_sha256(profile_path)
    if (pmu["agfi"], pmu["profile_sha256"]) != (pins["agfi"], profile_digest):
        raise ValueError("kit was built for a different FireSim profile")
    expected_elf = manifest["sizes"]["chip"]["sha256"]
    if file_sha256(kit / "chip.elf") != expected_elf or tested_elf_sha256 != expected_elf:
        raise ValueError("run ELF digest differs from the checked kit")
    console = uart.read_text(errors="replace")
    identity = reported(console, summary.read_text(errors="replace"))
    if any(not same(identity.get(key), value) for key, value in pins.items()):
        raise ValueError(f"missing or mismatched hardware identity: {identity}")
    if console.count("*** PASSED ***") != 1 or "*** FAILED ***" in console:
        raise ValueError("FireSim did not report one successful guest exit")
    prefix = manifest["runner"]["record_tag"] + " "
    rows = [line[len(prefix):] for line in console.splitlines() if line.startswith(prefix)]
    if not rows or rows[-1] != "COMPLETE" or rows.count("COMPLETE") != 1:
        raise ValueError("missing or duplicate guest completion")
    cycles = rows[0].removeprefix("STATUS 0 CYCLES ")
    if not rows[0].startswith("STATUS 0 CYCLES ") or not cycles.isascii() or not cycles.isdecimal() or int(cycles) <= 0:
        raise ValueError("guest did not report successful cycle readback")
    header = platform / "sw/pmu_check-src/tile_pmu_platform.h"
    content = header.read_bytes()
    if hashlib.sha256(content).hexdigest() != pmu["headers_sha256"][header.name]:
        raise ValueError("counter event map differs from the kit")
    descriptors = []
    for line in content.decode().splitlines():
        line = line.strip()
        if line.startswith("X("):
            _, ordinal, name, unit = next(csv.reader([line[2:line.index(")")]], skipinitialspace=True))
            descriptors.append((int(ordinal), name, unit))
    if [row[0] for row in descriptors] != list(range(pmu["count"])):
        raise ValueError("counter event map does not cover the declared ABI")
    pmu_rows = rows[1:1 + len(descriptors)]
    counters = {}
    for (_, name, unit), row in zip(descriptors, pmu_rows, strict=True):
        before, separator, value = row.partition(f"PMU {name} ")
        if before or not separator or not value.isdecimal() or int(value) >= 1 << pmu["bits"]:
            raise ValueError(f"missing or invalid PMU event {name}")
        counters[name] = {"value": int(value), "unit": unit}
    expected_hashes = []
    for item in manifest["deployment"]["hash_ranges"]:
        output = kit / "reference" / f"output_{item['index']:03}.bin"
        digest = file_sha256(output)
        expected_hashes.append(f"HASH {item['id']} {item['role']} {digest}")
    if rows[1 + len(descriptors):-1] != expected_hashes:
        raise ValueError("guest output hashes differ from the checked reference")
    return {"status": "PASS", "elf_sha256": expected_elf, "hardware": identity,
            "guest_cycles": int(cycles), "firesim": measurements(console), "pmu": counters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("uartlog", type=Path)
    parser.add_argument("hw_summary", type=Path)
    parser.add_argument("--tested-elf-sha256", required=True, help="Digest of the ELF used by the manager")
    args = parser.parse_args()
    print(json.dumps(check(args.platform, args.kit, args.uartlog, args.hw_summary, args.tested_elf_sha256), indent=2))


if __name__ == "__main__":
    main()
