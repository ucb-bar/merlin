# Environment variables

Merlin takes everything that differs from host to host from **environment variables**: where tools and simulators are installed, where output goes, which inputs a study uses. After these pages you can tell what a variable means, where to set it, and whether it is a setting of yours or a value Merlin passes to a program it starts.

## Start from the template

The root [.env.example](../../.env.example) lists the settings most hosts need, and each bundled design has its own template beside its **`spec/`** folder:

```sh
cp .env.example .env
cp examples/designs/gemmini/.env.example examples/designs/gemmini/.env
```

Fill in the paths you have and leave the rest empty. `merlin setup` does the same from a checkout that is already configured. A `.env` file is not read for every variable; [the first page](variables-read-from-env-files.md) says for which.

## List the variables from the code

One script reads the sources and prints every variable with its users, lookup and default:

```console
$ python -m tests.list_settings | grep -E 'MIN_FREE|OOT_JOBS'
| `MERLIN_MIN_FREE` | merlin | .env | (computed) | src/merlin/common/disk.py:36, src/merlin/common/disk.py:215 |
| `MERLIN_OOT_JOBS` | merlin | environment | - | src/merlin/oot/grading/run.py:523, src/merlin/oot/grading/run.py:536 |
```

The third column shows that the first variable may sit in a `.env` file and the second must be exported. `python -m tests.list_settings --undocumented` prints the variables Merlin uses that neither these pages nor a template names.

## Names that follow a pattern

| Pattern | Names | Explained in |
| --- | --- | --- |
| `MERLIN_EXT_<NAME>` | A checkout or build of an external project, such as a simulator | [Variables for simulators](variables-for-simulators.md) |
| `MERLIN_<DESIGN>_<WHAT>` | An input that belongs to one design: `FACTS`, `FIR`, `GENERIC_HW`, `OOT_SOURCE` | [Variables for tools and toolchains](variables-for-tools-and-toolchains.md) |
| `MERLIN_<TOOL>` | The path of one executable, such as `MERLIN_LLVM_OBJDUMP` for `llvm-objdump` | [Variables for tools and toolchains](variables-for-tools-and-toolchains.md) |
| `MERLIN_IMAGE_<NAME>`, `MERLIN_<NAME>_BASELINE`, `MERLIN_<NAME>_QUALIFICATION` | Inputs of a study | [Variables for study inputs](variables-for-study-inputs.md) |
| `MERLIN_TEST_<NAME>` | An input of one integration test | [Variables for undistributed test inputs](variables-for-undistributed-test-inputs.md) |

`<DESIGN>` is the upper-case name of a design directory, for example `MX_GEMMINI` for `examples/designs/mx_gemmini`.

## Pages in reading order

1. [Variables read from .env files](variables-read-from-env-files.md)
2. [Variables for output and checkout setup](variables-for-output-and-checkout-setup.md)
3. [Variables for tools and toolchains](variables-for-tools-and-toolchains.md)
4. [Variables for simulators](variables-for-simulators.md)
5. [Variables for caches and parallel runs](variables-for-caches-and-parallel-runs.md)
6. [Variables for study inputs](variables-for-study-inputs.md)
7. [Variables set for child processes](variables-set-for-child-processes.md)
8. [Variables of the tutorial notebooks](variables-of-the-tutorial-notebooks.md)
9. [Variables for undistributed test inputs](variables-for-undistributed-test-inputs.md)
10. [Variables internal to the test suite](variables-internal-to-the-test-suite.md)

Next: [Variables read from .env files](variables-read-from-env-files.md)
