# Variables internal to the test suite

The variables on this page are hooks of the **test suite**. They switch groups of tests on, size a test run or connect a test to its helper program. They are not settings of Merlin and no command reads them. After this page you can recognise them in the workflow and in a test log.

## Switches for a provisioned host

A test that needs installed tools, and not only a path, waits for a switch that says the host is ready.

| Variable | Says that |
| --- | --- |
| `MERLIN_DEVICE_CI=1` | The external compilers and simulators of the device test are installed. The `hardware` job of the workflow sets it. |
| `MERLIN_RUNTIME_TEST_HOST=1` | The MLIR tools, Spike and the RISC-V toolchain are installed. |
| `MERLIN_TEST_HOST_PROBES`, `MERLIN_TEST_NATIVE_PROBES` | The simulators that the probe tests run are installed. |
| `MERLIN_TEST_MX_LOADS=1` | The RISC-V toolchain and the `spike-mx` simulator are installed. |
| `MERLIN_TEST_FPGA=1` | An FPGA run may be started. |
| `MERLIN_EXHAUSTIVE_READS` | The read-port test may sweep every combination, which takes long. |

```sh
MERLIN_DEVICE_CI=1 python -m tests.ci hardware
```

runs the suite that the `hardware` job runs. The [tests guide](../../tests/README.md) says what each suite needs.

## Reports and sizes

| Variable | Default | Meaning |
| --- | --- | --- |
| `MERLIN_MUTATION_REPORT` | unset | A directory. The mutation suite writes one verdict per changed schedule there, and the workflow uploads it. |
| `PLANTED_OUT` | set by the test | The file that receives one JSON line per planted mistake. |
| `PLANTED_SCHEDULES` | `2` | Schedules taken per checker and test file. |
| `PLANTED_EACH` | `5` | Mistakes of each kind per schedule. |
| `PLANTED_SECONDS` | `12` | Time limit per schedule. |
| `PLANTED_BLIND` | unset | Any value makes the checkers accept everything, to show what the executors catch alone. |
| `PLANTED_KEEP` | unset | A folder that keeps every schedule with a wrong result. |

The `PLANTED_` variables belong to [planted_mistakes.py](../../tests/planted_mistakes.py), which explains the method in its first lines.

## Helpers of single tests

`FAKE_CODEX_SCENARIO` and `FAKE_CODEX_LOG` tell the stand-in agent program of the unit tests what to play and where to log.

## What the suite sets for every test

[conftest.py](../../tests/conftest.py) gives each test its own `MERLIN_CACHE` in a temporary folder and sets `MERLIN_MIN_FREE=0`. A test therefore never writes into your cache and never stops for lack of **disk space**. Values you export for these two variables are replaced while tests run.

Next: [Vector figures](../figures/README.md)
