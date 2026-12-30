# Variables read from .env files

Merlin never loads a **`.env`** file into the process environment. Each lookup decides for itself whether it also reads the file. After this page you know which variables you can keep in a `.env` file and which you must export.

## The lookup order

A lookup that reads `.env` files takes the first value it finds:

1. the process environment,
2. `examples/designs/<design>/.env`, when the command works on one design,
3. `.env` at the root of the checkout.

A file holds `KEY=VALUE` lines and `#` comments:

```sh
# .env
MERLIN_EXT_CHIPYARD=/opt/chipyard
MERLIN_MIN_FREE=50G
```

Both lines take effect, because both variables are in the table below. `merlin oot sims` prints, for each simulator, the variables it looked up and which of them are unset.

## Variables a .env file can set

| Variables | Read from |
| --- | --- |
| `MERLIN_EXT_<NAME>` and every other variable that a simulator declaration names in an `"env"` entry | design `.env`, root `.env` |
| `MERLIN_EXT_SEARCH`, `MERLIN_EXT_READONLY`, `MERLIN_GSIM_REQUIRE_RECEIPT` | design `.env`, root `.env` |
| `MERLIN_<DESIGN>_FACTS`, `MERLIN_<DESIGN>_FIR`, `MERLIN_<DESIGN>_GENERIC_HW`, `MERLIN_<DESIGN>_SOURCE_ROOT`, `MERLIN_<DESIGN>_OOT_SOURCE`, `MERLIN_CIRCT_FACTS`, `MERLIN_CIRCT_INPUT`, `MERLIN_FIRTOOL`, `MERLIN_CIRCT_OPT` | design `.env`, root `.env` |
| `MERLIN_EXT_CHIPYARD`, `RISCV`, `MERLIN_MLIR_INSTALL`, `LLVM_BIN`, `MLIR_DIR`, `MERLIN_M2M_DIR`, `MERLIN_LEAN_PROJECT`, `MERLIN_LAKE`, `MERLIN_RTL_FACTS` | root `.env` |
| `MERLIN_CACHE`, `MERLIN_MIN_FREE`, `MERLIN_CACHE_BUDGET`, `MERLIN_IDLE_DAYS` | root `.env` |
| `MERLIN_VENV` | root `.env`, by `merlin setup` |
| `MERLIN_AGENT_DENY` | root `.env`, joined with the value in the environment |
| The inputs a study declares | root `.env`, by `merlin agent prepare` |

## Variables that must be exported

Every other variable is read from the process environment only. A line for it in `.env` has no effect. The common cases:

```sh
export MERLIN_OUT_ROOT=/data/merlin-out
export MERLIN_CPUS=16
export MERLIN_OOT_JOBS=4
```

`MERLIN_OUT_ROOT` is a special case. From a `.env` file it moves the default location of the cache, and `merlin setup` reads it there. The output tree itself moves only when the variable is exported.

The paths of single tools, such as `MERLIN_MLIR_OPT`, are another. Most commands read them from a `.env` file as well; the code comparison tool (CCA) and the inspection of a captured program read the environment only. Export them to cover both.

## Check what a command sees

`merlin setup --dry-run` prints the files it would write and the variables a template leaves unset, and changes nothing. For one variable, ask the lookup itself:

```console
$ python -c "from merlin.common.paths import env; print(env('MERLIN_MIN_FREE'))"
50G
```

The call returns the value from the environment or from the root `.env`, as the command would see it.

Next: [Variables for output and checkout setup](variables-for-output-and-checkout-setup.md)
