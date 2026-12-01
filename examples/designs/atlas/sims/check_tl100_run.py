"""Verify a TL100 run's platform, completion, output hashes and complete PMU snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from merlin.oot.engines.drivers.firesim import measurements, reported, same


def check(platform: Path, kit: Path, uart: Path, summary: Path, tested_elf_sha256: str):
    profile_path = platform / "platform.json"
    profile = json.loads(profile_path.read_text())
    manifest = json.loads((kit / "manifest.json").read_text())
    pmu = manifest["runner"]["pmu"]
    pins = profile["remote"]
    profile_digest = hashlib.sha256(profile_path.read_bytes()).hexdigest()
    if (pmu["agfi"], pmu["profile_sha256"]) != (pins["agfi"], profile_digest):
        raise ValueError("kit was built for a different FireSim profile")
    expected_elf = manifest["sizes"]["chip"]["sha256"]
    with (kit / "chip.elf").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_elf or tested_elf_sha256 != expected_elf:
            raise ValueError("run ELF digest differs from the checked kit")
    console = uart.read_text(errors="replace")
    identity = reported(console, summary.read_text(errors="replace"))
    if any(not same(identity.get(key), value) for key, value in pins.items()):
        raise ValueError(f"missing or mismatched hardware identity: {identity}")
    if len(re.findall(r"\*\*\* PASSED \*\*\*", console)) != 1 or "*** FAILED ***" in console:
        raise ValueError("FireSim did not report one successful guest exit")
    record_tag = re.escape(manifest["runner"]["record_tag"])
    rows = re.findall(rf"^{record_tag} (.*)$", console, re.MULTILINE)
    if not rows or rows[-1] != "COMPLETE" or rows.count("COMPLETE") != 1:
        raise ValueError("missing or duplicate guest completion")
    status = re.fullmatch(r"STATUS 0 CYCLES ([0-9]+)", rows[0])
    if status is None or int(status[1]) <= 0:
        raise ValueError("guest did not report successful cycle readback")
    header = platform / "sw/pmu_check-src/tile_pmu_platform.h"
    content = header.read_bytes()
    if hashlib.sha256(content).hexdigest() != pmu["headers_sha256"][header.name]:
        raise ValueError("counter event map differs from the kit")
    descriptors = re.findall(r'^\s*X\(\w+,\s*(\d+),\s*"([^"]+)",\s*"([^"]+)"\)', content.decode(), re.MULTILINE)
    if [int(row[0]) for row in descriptors] != list(range(pmu["count"])):
        raise ValueError("counter event map does not cover the declared ABI")
    pmu_rows = rows[1:1 + len(descriptors)]
    counters = {}
    for (_, name, unit), row in zip(descriptors, pmu_rows, strict=True):
        match = re.fullmatch(rf"PMU {re.escape(name)} (\d+)", row)
        if match is None or int(match[1]) >= 1 << pmu["bits"]:
            raise ValueError(f"missing or invalid PMU event {name}")
        counters[name] = {"value": int(match[1]), "unit": unit}
    expected_hashes = []
    for item in manifest["deployment"]["hash_ranges"]:
        output = kit / "reference" / f"output_{item['index']:03}.bin"
        with output.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected_hashes.append(f"HASH {item['name']} {item['role']} {digest}")
    if rows[1 + len(descriptors):-1] != expected_hashes:
        raise ValueError("guest output hashes differ from the checked reference")
    return {"status": "PASS", "elf_sha256": expected_elf, "hardware": identity,
            "guest_cycles": int(status[1]), "firesim": measurements(console), "pmu": counters}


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
