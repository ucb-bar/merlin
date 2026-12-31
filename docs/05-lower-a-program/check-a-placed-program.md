# Check a placed program

Lowering checks its result twice, numerically and structurally. After this page you can read both results and repeat the structural check.

## The numerical check

The check phase runs the original and the placed program in a [reference interpreter](../../src/merlin/verification/reference.py) on the inputs of the bundle. It compares every output **bit for bit**, and every conversion to INT8 that contributes to one. No accelerator runs. The result of the [lowering example](README.md) is in `lowering.json`:

```json
"check": {"transforms": [],
          "final": {"ok": true, "outputs_bit_exact": [true],
                    "conversions_compared": 3, "differing_conversions": []}}
```

Three conversions were compared and none differs. With `--check each`, `transforms` holds one result per optional pass, so a wrong pass is named. A passing check covers the inputs of the bundle only.

One phase before that may change numbers. A matmul unit for short floats returns **rounded** sums, while PyTorch adds a bias first and rounds once. If such a unit can take a matmul, the `round` phase writes the additional rounding into the program and compares its outputs with those of PyTorch: integers bit for bit, floats within `REWRITTEN` in [numerical.py](../../src/merlin/verification/numerical.py). The result is `rounded` in `lowering.json`, and the check phase then starts from the rounded program.

## The program schedule

`program-schedule.mlir` lists the host steps and dispatches of the entry function in order:

```mlir
"schedule.program"() <{entry = "forward", source_sha256 = "969ecf9c…", residency_requests = []}> ({
  %13, ... = "schedule.host"(%11) <{operations = array<i64: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9>}> : ...
  %19 = "schedule.dispatch"(%18, %8) <{operation = 10 : i64, callee = "__merlin_dispatch_1",
          unit = "gemmini", mapping = "matmul", ...}> : (...) -> tensor<16x4xi32>
```

Ten host operations run first, then the first dispatch reads one of their results, `%18`.

After you or a tool edit a placed program, rebuild the schedule and compare it with the saved one:

```sh
merlin schedule program out/placed/forward/interface.mlir \
  --schedule out/placed/forward/program-schedule.mlir --out out/verified
```

The command fails when an effect changed its position or two results of equal shape were swapped. A numerical check misses both on inputs that happen to agree.

Next: [Quantization and its effect on fusion](quantization-and-its-effect-on-fusion.md)
