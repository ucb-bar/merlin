---
name: public-check
description: Run the public requantize examples against kernel.py in the workspace. Use after every change to kernel.py.
---

From the workspace root, run:

    python3 .agents/skills/public-check/check.py

It prints `ok`, or one `FAIL` line per wrong case, and exits non-zero on failure.
Passing it is necessary but not sufficient: the grader also tests rounding ties,
saturation and edge cases.
