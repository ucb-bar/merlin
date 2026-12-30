"""Check two upstream schedule receipts independently of instance admission.

Every fence is assumed to finish its batch before the next starts. Epochs
are ordering constraints, never cycle estimates or observed completions.
"""

from dataclasses import replace

import pytest

from merlin.contracts.authored import load_systems
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.schedule import Buffer, Issue, Resource, place
from tests.integration.contracts.test_system_issuer import DESIGN, physical_packets


def allocations(fmt):
    sources = []
    (system,), _ = load_systems(DESIGN / "spec", components=sources)
    port = system.fabric.mailbox.port
    _, program, packets = physical_packets(fmt)
    plan = program["plan"]
    depth = system.fabric.receiver_storage()["scratchpad"]["rows"]
    packing = 2 if fmt == "fp4" else 1
    assert depth * 2 == plan["scratchpad_rows"]
    assert plan["shape"] == program["shape_mnk"] == [256, 256, 256]
    m, n, k = plan["tile"]
    left, right, result = (plan[key] for key in ("a_rows", "b_rows", "c_rows"))
    assert m * n * 2 == result * 16

    stream = iter(port.inspect(sources[1], tuple(map(tuple, packets))))
    buffers, issues = [], []
    loaded, stored, writes = {}, set(), set()
    tile = epoch = 0
    closed = False
    load_pitch = store_pitch = None
    bounds = local = None
    users = set()
    for step in program["steps"]:
        if not step["command"]:
            issues.append(Issue(str(epoch), "batch", epoch, 1, epoch + 1, uses=tuple(sorted(users))))
            epoch += 1
            users.clear()
            if closed:
                assert stored == set(range(result))
                stored.clear()
                tile += 1
                closed = False
            continue
        packet = next(stream)
        name = packet["instruction"]
        src, dst = (packet["fields"].get(key, {}) for key in ("rs1", "rs2"))
        wave = step["wave"]
        output = f"{tile}.output"
        if name == "CONFIG":
            if packet["form"] == "load":
                load_pitch = dst["byte_stride"]
            if packet["form"] == "store":
                store_pitch = dst["byte_stride"]
        elif name == "MVIN":
            host = step["command"]["rs1"]
            role = host["buffer"]
            token = f"{tile}.{wave}.{role}"
            users.add(token)
            assert load_pitch == (128 if fmt == "fp4" and role == "weight" else 256)
            assert dst["destination_rows"] == dst["destination_columns"] == 16
            start = dst["destination_row"]
            # Recover each 16x16 source panel. FP4 packs along M for
            # activations and along N for weights, leaving K unchanged.
            rows = loaded.setdefault(token, set())
            iphase = tile // (256 // n) * m
            jphase = tile % (256 // n) * n
            if role == "activation":
                origin = iphase // packing * load_pitch + wave * k
                width = k
            else:
                assert role == "weight"
                origin = wave * k * load_pitch + jphase // packing
                width = n // packing
            block_row, column = divmod(len(rows), width)
            assert host["byte_offset"] == origin + block_row * load_pitch * 16 + column
            for i in range(start, start + 16):
                assert i not in rows
                rows.add(i)
        elif name == "LOOP_WS_CONFIG_BOUNDS":
            assert not any(src.values())
            bounds = dst
        elif name == "LOOP_WS_CONFIG_SPAD_AB":
            local = src["a"], dst["b"]
        elif name == "LOOP_WS":
            assert bounds and local and dst["spad_only"]
            assert bounds["i"] * bounds["k"] * 16 == left
            assert bounds["k"] * bounds["j"] * 16 == right
            assert src["accumulate"] == (wave != 0)
            for role, first, count in (("activation", local[0], left), ("weight", local[1] - right, right)):
                token = f"{tile}.{wave}.{role}"
                assert loaded.pop(token) == set(range(first, first + count))
                buffers.append(Buffer(token, "rows", count, base=first, alignment=16))
                users.add(token)
            if not dst["skip_stages"] & 16:
                assert wave == len(plan["waves"]) - 1
                assert dst["c_spad_row"] == plan["c_spad_dest"]
                buffers.append(Buffer(output, "rows", result, base=dst["c_spad_row"], alignment=16))
                users.add(output)
            bounds = local = None
        elif name == "VPU_EXEC":
            assert src["src1"] == src["dst"] == plan["c_spad_dest"] and src["rows"] == result
            assert "unavailable" in packet
            users.add(output)
        elif name == "MVOUT":
            users.add(output)
            closed = True
            host = step["command"]["rs1"]
            assert store_pitch == dst["source_columns"] == 16 and host["buffer"] == "output_bf16"
            if fmt == "fp4":
                expected = tile * m * n * 2 + len(stored) * 16
            else:
                expected = (tile // (256 // n) * m + len(stored) // 16) * 512 + tile % (256 // n) * n * 2
            assert host["byte_offset"] == expected
            for i in range(dst["source_rows"]):
                offset = dst["source_row"] + i - plan["c_spad_dest"]
                assert offset not in stored
                stored.add(offset)
                address = host["byte_offset"] + i * store_pitch
                assert address % 16 == 0 and address not in writes
                writes.add(address)
    assert next(stream, None) is None and not (loaded or stored or users)
    assert tile == len(plan["output_tiles"]) and writes == set(range(0, 256 * 256 * 2, 16))
    return depth, buffers, issues


@pytest.mark.parametrize("fmt,epochs", [("fp8", 21), ("fp4", 33)])
def test_row_remap_requires_interference_checks(fmt, epochs):
    rows, buffers, issues = allocations(fmt)
    assert len(issues) == epochs

    def verify(capacity, proposal):
        return place({"rows": RowLayout(capacity)}, [Resource("batch")], issues, proposal, budget=1)

    verify(rows * 2, buffers)
    with pytest.raises(ValueError, match="invalid fixed placement"):
        verify(rows, buffers)
    projected = [replace(b, base=b.base % rows) for b in buffers]
    witness = verify(rows, projected)
    assert all(witness.lifetimes[b.name].stop <= epochs for b in projected)

    # A legal row number can still put the last weight tile inside the output.
    result = next(b for b in projected if b.name == "0.output")
    final = next(b for b in reversed(projected) if b.name.startswith("0.") and b.name.endswith(".weight"))
    alias = replace(final, base=result.base + result.rows - final.rows)
    with pytest.raises(ValueError, match="overlap rows"):
        verify(rows, [alias if b == final else b for b in projected])
