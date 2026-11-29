"""Grader for the requantize example. Prints one JSON verdict for the loop.

Usage: python3 grade.py {public,hidden}
Reads the workspace to grade from MERLIN_LOOP_WORKSPACE.
"""

import importlib.util
import json
import os
import signal
import sys


def reference(acc, scale, zero_point):
    return [max(-128, min(127, round(a * scale) + zero_point)) for a in acc]


PUBLIC = {
    "basic": ([0, 10, -10], 0.5, 0),
    "zero_point": ([100, 200], 0.25, 3),
    "saturate_high": ([1000], 1.0, 0),
}
HIDDEN = {
    "ties_to_even": ([1, 3, 5, -1, -3, -5], 0.5, 0),
    "saturate_low": ([-1000, -129, -128], 1.0, 0),
    "zero_point_before_clamp": ([126, 127, -130], 1.0, -2),
    "int32_extremes": ([2**31 - 1, -(2**31)], 1 / 65536, 0),
    "empty": ([], 0.5, 0),
    "fractional_scale": ([7, 9, 11, -7], 0.3, 1),
}


def main(tier):
    cases = PUBLIC if tier == "public" else HIDDEN
    path = os.path.join(os.environ["MERLIN_LOOP_WORKSPACE"], "kernel.py")
    signal.alarm(20)
    try:
        spec = importlib.util.spec_from_file_location("kernel", path)
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
    except Exception as exc:
        print(json.dumps({"passed": False, "summary": f"kernel.py failed to import: {exc!r}", "checks": []}))
        return
    checks = []
    for name, (acc, scale, zp) in cases.items():
        want = reference(acc, scale, zp)
        try:
            got = kernel.requantize(list(acc), scale, zp)
            ok = got == want
            detail = (
                "" if ok else (f"wrong output on {len(acc)} values" if tier == "hidden" else f"got {got}, want {want}")
            )
        except Exception as exc:
            ok, detail = False, f"raised {type(exc).__name__}"
        checks.append({"name": name, "passed": ok, "detail": detail})
    passed = all(c["passed"] for c in checks)
    print(
        json.dumps(
            {
                "passed": passed,
                "checks": checks,
                "summary": f"{sum(c['passed'] for c in checks)}/{len(checks)} {tier} cases",
            }
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
