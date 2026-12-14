import subprocess
import sys
from pathlib import Path


def test_product(tmp_path):
    root = Path(__file__).resolve().parents[2]
    activation, weight = bytearray(1024), bytearray(1024)
    activation[992] = 0x38  # +1
    weight[992] = 0xc0  # -2
    a, w, out = [tmp_path / f for f in ("a.bin", "w.bin", "result.bin")]
    a.write_bytes(activation)
    w.write_bytes(weight)
    subprocess.run([sys.executable, root / "tools/run_tile.py",
                    root / "tests/tile/mxu0_matmul.mlir", "mxu0_matmul", a, w, out], check=True)
    assert out.read_bytes() == bytes(2046) + b'\x00\xc0'

