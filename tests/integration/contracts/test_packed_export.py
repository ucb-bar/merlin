"""Compare the declared input layout with a pinned independent CPU header exporter."""

import hashlib
import os
import re
import runpy
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.numerics.mx_block import _unpack
from merlin.contracts.numerics.packed_storage import launch_storage, packed_reductions


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_MX_CHAIN"), reason="set MERLIN_TEST_MX_CHAIN to a gemmini-rocc-tests checkout with mx/golden/lut_golden_model.py")
@pytest.mark.parametrize("native", [False, True])
def test_independent_code_scale_and_lookup_planes(tmp_path, native):
    torch = pytest.importorskip("torch")
    # gemmini-rocc-tests a8e1f335. Use the public exporter directly, without Merlin's quantizer.
    source = Path(os.environ["MERLIN_TEST_MX_CHAIN"]) / "mx/golden/lut_golden_model.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "cf7d2b61dc88ec0cdd5cc0685233b1f38d48bfedb3e67abf38cfaa3ed321eb00"
    export = runpy.run_path(str(source))["write_c_header_tiled_hw"]
    design = load_design("examples/designs/mx_gemmini/spec")
    mapping = "matmul_fp6_lut"
    fmt = packed_reductions(design.numerics)[design.software["mappings"][mapping]["reduction"]]
    layout = fmt.native if native else fmt.tile
    size = layout.group_size
    rng = torch.Generator().manual_seed(219)
    header = tmp_path / "golden.h"

    def payload(name, width=1):
        data = re.search(" " + name + r"\[.*?\] = \{(.*?)\};", header.read_text(), re.DOTALL)
        assert data
        return b"".join(int(x, 16).to_bytes(width, "little") for x in re.findall(r"0x[0-9a-fA-F]+", data[1]))

    tested = corrupted = 0
    for m, n, k in ((32, 32, 32), (32, 64, 64), (64, 32, 96)):
        a, b = (torch.randint(16, shape, generator=rng) for shape in ((m, k), (k, n)))
        ae, be = (torch.randint(-5, 5, shape, generator=rng) for shape in ((m, k // 32), (k // 32, n)))
        count = 1 if native else m // size
        ab = torch.randint(-7, 8, (count, 16), generator=rng).float() / 4
        if native:
            ab = ab.repeat(m // size, 1)
        bb = torch.randint(-7, 8, (n // size, 16), generator=rng).float() / 4
        export(str(header), m, k, n, 32, "fp6:e3m2", "bf16", "fpe8m0", 4, a, b, 2.0**ae, 2.0**be,
               torch.zeros(m, n), torch.zeros(m, n, dtype=torch.int), torch.ones(m, n // 32), ab, bb, ab)
        launch = launch_storage(design, mapping, (m, n, k))
        assert launch["fits"]
        for role, base, scales, table, extent in (("activation", a, ae.T, ab, m), ("weight", b, be, bb, n)):
            left = role == "activation"
            codes = payload("A_in_hw" if left else "B_in")
            exponents = payload("A_scales_row" if left else "B_scales_col")
            entries = payload("A_lut" if left else "B_lut", 4)
            assert exponents == bytes((scales + 127).reshape(-1).tolist())
            assert [len(codes), len(exponents), len(entries)] == [
                launch[role][plane] for plane in ("codes", "scales", "native_tables" if native else "virtual_tables")
            ]
            # The virtual reader consumes one table per pair. Broadcast a native table to its constituent pairs.
            if native:
                step = layout.table_bytes
                copies = size // fmt.tile.group_size
                entries = b"".join(entries[i:i + step] * copies for i in range(0, len(entries), step))
            decoded, readback = _unpack(codes + exponents + entries, extent, k, 32, "fp6_lut", activation=left)
            assert readback == exponents
            for i in range(extent):
                for t in range(k):
                    row, column = (i, t) if left else (t, i)
                    offset, bit = fmt.storage_offset(role, row, column, k if left else n // 2)
                    index = int(base[row, column])
                    assert (codes[offset] >> bit) & 15 == index
                    corrupted += ((codes[offset] >> (4 - bit)) & 15) != index
                    tested += 1
                    significand, exponent = decoded[i][t]
                    assert significand * 2.0**exponent == float(table[i // size, index])
    assert tested == 17408 and corrupted > tested * 0.9
