#!/usr/bin/env python3
"""Every one of the 2**32 operands of i32 -> f32 chains: the plane circuit against the host's IEEE binary32 unit.

    taskset -c 0-11 python3 tests/exhaust_promoted.py [chain ...]      (chain: comma separated *C, /C and +C stages)

The circuit is printed as C which performs the device's own steps (exact integer loads, int32 sums, one binary32
readout) and is compiled with gcc for AVX2.  A chain takes about 15 core minutes."""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gemmini_oot.linalg import native_float as nf  # noqa: E402
from gemmini_oot import promote  # noqa: E402
from gemmini_oot.planes import Circuit  # noqa: E402

DEFAULT = ["", "*-0.0", "*-0.5", "*2,+0.0", "+0.5", "+1", "+-1", "+2", "+-2", "+4", "+-0.5", "+16777217.5e-1", "*-1,+65536",
           "*0.25,+0.0000152587890625", "+3,*-4,+-70000",
           "*0.1", "/0.1", "/3", "*3e38", "/3e38", "*0.1,*1e-38", "/255,+-0.45,/0.225"]


def stages(text):
    """(circuit stages by the package's own evaluator, C statements of the source arithmetic)."""
    v, code = nf.Chain(nf.LiveInt()), []
    for s in filter(None, text.split(",")):
        c = np.float32(s[1:])
        v = nf.apply(nf.S.E({"*": "arith.mulf", "/": "arith.divf", "+": "arith.addf"}[s[0]], "f32"), [v, nf.Known("f32", nf.words(c))], ())
        code.append(f"y {s[0]}= {float(c).hex()}f;")
    if not isinstance(v, nf.Chain):
        raise SystemExit(f"{text}: outside the rule")
    return v, " ".join(code)


def program(text):
    st, source = stages(text)
    c = Circuit()
    for _ in range(4):
        c.input()
    planes = promote.chain(c, st)
    body = [f"int32_t v{p.id} = (int8_t)(x >> {8 * i});" for i, p in enumerate(c.inputs)]
    for n in c.live(planes):
        acc = " + ".join([str(n.bias)] + [f"{k} * v{n_.id}" if n_.amp == 1 else f"({k} & -(v{n_.id} != 0))"
                                         for n_, k in n.loads])
        a = f"(float)({acc})"
        a = f"_max({a})" if n.relu else a
        body.append(f"int32_t v{n.out.id} = readout({a} * {float(np.float32(n.scale)).hex()}f);")
    word = " | ".join(f"(uint32_t)(uint8_t){p if isinstance(p, int) else f'v{p.id}'} << {8 * i}" for i, p in enumerate(planes))
    return """#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static inline float _max(float a) { return a > 0 ? a : 0; }
static inline int32_t readout(float a) { a = rintf(a); a = a > 127 ? 127 : a; a = a < -128 ? -128 : a; return (int32_t)a; }
int main(int argc, char **argv) {
  uint64_t part = strtoull(argv[1], 0, 0), bad = 0, seen = 0;
  for (uint64_t base = part << 26; base < (part + 1) << 26; base += 4096) {
    uint32_t got[4096], want[4096];
    for (int i = 0; i < 4096; i++) {
      int32_t x = (int32_t)(uint32_t)(base + i);
      %s
      got[i] = %s;
    }
    for (int i = 0; i < 4096; i++) { float y = (float)(int32_t)(uint32_t)(base + i); %s memcpy(want + i, &y, 4); }
    for (int i = 0; i < 4096; i++) {
      if (got[i] != want[i] && !bad++) fprintf(stderr, "x=%%d got %%08x want %%08x\\n", (int32_t)(uint32_t)(base + i), got[i], want[i]);
      seen++;
    }
  }
  printf("%%llu %%llu\\n", (unsigned long long)seen, (unsigned long long)bad);
}
""" % ("\n      ".join(body), word, source)


def main():
    cores = len(os.sched_getaffinity(0))
    failed = False
    for text in sys.argv[1:] or DEFAULT:
        with tempfile.TemporaryDirectory() as d:
            src, exe = Path(d, "c.c"), Path(d, "c")
            src.write_text(program(text))
            subprocess.run(["gcc", "-O3", "-mavx2", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math", "-o", exe, src, "-lm"], check=True)
            with ThreadPoolExecutor(cores) as pool:
                rows = list(pool.map(lambda i: subprocess.run([exe, str(i)], check=True, capture_output=True, text=True), range(64)))
        seen, bad = (sum(int(r.stdout.split()[i]) for r in rows) for i in (0, 1))
        failed |= bad > 0 or seen != 1 << 32
        print(f"{text or 'conversion':34s} {seen} operands, {bad} wrong", *[r.stderr.strip() for r in rows if r.stderr][:2], flush=True)
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
