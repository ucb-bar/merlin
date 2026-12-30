"""Public examples for requantize, run against kernel.py in the current directory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from kernel import requantize  # noqa: E402

CASES = [
    (([0, 10, -10], 0.5, 0), [0, 5, -5]),
    (([100, 200], 0.25, 3), [28, 53]),
    (([1000], 1.0, 0), [127]),
]

failed = 0
for (acc, scale, zp), want in CASES:
    got = requantize(acc, scale, zp)
    if got != want:
        failed += 1
        print(f"FAIL requantize({acc}, {scale}, {zp}) = {got}, want {want}")
print("ok" if not failed else f"{failed} failed")
sys.exit(1 if failed else 0)
