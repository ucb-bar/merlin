"""One FireSim slot can report several independently checked warm programs."""

from contextlib import nullcontext
from pathlib import Path

import pytest

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.oot.grading import campaign, frozen, measurement as m, sequence
from tests.unit.oot.test_oot_firesim import engine_with, uartlog


def output(i, digest, cycles):
    return (f"merlin-sequence begin {i} {digest}\n"
            f"merlin-oot-run cycles={cycles} mismatches=0\n"
            f"merlin-sequence end {i} {digest}\n")


def test_separate_measurements_and_guests():
    ids = ["a" * 64, "b" * 64]
    first, second = [output(i, d, 10 + i) for i, d in enumerate(ids)]
    log = first + second
    assert sequence.timings(log, ids) == [10, 11]
    for changed in (second + first, first, second, log + first, log.replace("cycles=11", "cycles=0"),
                    log.replace("mismatches=0", "mismatches=1"), log.replace(ids[0], ids[1])):
        with pytest.raises(ValueError):
            sequence.timings(changed, ids)


def test_grading_keeps_per_case_evidence(tmp_path, monkeypatch):
    rows = [dict(name=f"historical/case{i}", tier="historical", protocol=m.WARM_PROTOCOL,
                 model_cycles=10+i, reference_cycles=20, elf_sha256=str(i)*64) for i in range(7)]
    lanes = sequence.partition(rows, 3)
    assert sorted(i for lane in lanes for i in lane) == list(range(len(rows)))
    assert sorted(map(len, lanes)) == [2, 2, 3]

    def log(slot, file):
        return uartlog(slot, file, "".join(output(i, rows[k]["elf_sha256"], 50+k)
                                          for i, k in enumerate(lanes[slot])))

    device, wrapper = engine_with(log, monkeypatch)
    monkeypatch.setattr(device, "hold", lambda **kwargs: nullcontext())
    plan = dict(hardware=frozen._hardware(device), cases=rows, limit=device.limit(), boots=[])
    jobs = []
    for i, lane in enumerate(lanes):
        elf = tmp_path / f"sequence-{i}.elf"
        elf.write_bytes(bytes(lane))
        boot = dict(name=f"boot/{i}", tier="historical", elf_sha256=sha256_file(elf),
                    guests=[dict(name=rows[k]["name"], elf_sha256=rows[k]["elf_sha256"]) for k in lane])
        plan["boots"].append(boot)
        jobs.append((i, elf, boot))
    frozen._submit(jobs, device, tmp_path, canonical_sha256(plan))
    assert len(wrapper.calls) == 1
    points, hashes = campaign.boot_results(tmp_path, plan)
    assert len(set(hashes.values())) == 3
    assert [points[row["name"]]["cycles"] for row in rows] == list(range(50,57))
    path = tmp_path / "receipts/0000/result.json"
    original = m.read(path)
    m.write(path, dict(original, guest_cycles=[1]*len(lanes[0])))
    with pytest.raises(ValueError, match="sequence timings"):
        campaign.boot_results(tmp_path, plan)
    m.write(path, original)
    jobs[0][1].write_bytes(b"changed")
    with pytest.raises(ValueError, match="image changed"):
        campaign.boot_results(tmp_path, plan)


def test_historical_gate_precedes_model_link(tmp_path, monkeypatch):
    one = dict(tier="historical", name="historical/x", protocol=m.WARM_PROTOCOL, model_cycles=1, elf_sha256="b"*64)
    plan = dict(commit="a"*40, cases=[one], hardware={"run": {"batch": 1}})
    m.write(tmp_path / "plan.json", dict(plan, boots=[dict(guests=[dict(name=one["name"], elf_sha256="b"*64)])]))
    monkeypatch.setattr(frozen, "prepare", lambda: (plan, [(Path("x"), one)], None))
    with pytest.raises(ValueError, match="every historical"):
        campaign.models(tmp_path / "models", tmp_path, extra=[], execute=True)


def test_sequence_relinks_identically_in_separate_directories(tmp_path):
    from merlin.runtime.toolchain import Tools, ToolsMissing

    try:
        tools = Tools.find()
    except ToolsMissing as exc:
        pytest.skip(f"requires the RV64 toolchain and riscv-tests: {exc}")
    source = tmp_path / "guest.c"
    source.write_text("int main(void) { return 0; }\n")
    guest = tmp_path / "guest.elf"
    tools.link([source], guest)
    inputs = [(guest, sha256_file(guest))]
    first = sequence.link(inputs, tmp_path / "one.elf", tools=tools)
    second = sequence.link(inputs, tmp_path / "two.elf", tools=tools)
    assert first == second == sha256_file(tmp_path / "two.elf")
    guest.write_bytes(guest.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed sequence input"):
        sequence.link(inputs, tmp_path / "tampered.elf", tools=tools)
