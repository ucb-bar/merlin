# Variables for output and checkout setup

These variables say where a checkout writes and how **`merlin setup`** prepares one. After this page you can move the output of a checkout and set up a second checkout that reuses the first.

## Where Merlin writes

| Variable | Default | Meaning |
| --- | --- | --- |
| `MERLIN_OUT_ROOT` | `out/` in the checkout | Root of the [output tree](../12-output-directories-and-cache/README.md). Export it; [a `.env` line moves only the cache](variables-read-from-env-files.md#variables-that-must-be-exported). |
| `MERLIN_CACHE` | `$MERLIN_OUT_ROOT/cached` | The [shared cache](../12-output-directories-and-cache/cache-shared-between-runs.md). Point several checkouts at one directory to share models, builds and simulator checkouts. |
| `MERLIN_WORK_DIR` | the checkout | Writable root for scratch files and for the default `out/`. An installed package without a checkout uses the current directory. |
| `MERLIN_REPO_ROOT` | the checkout that holds the running code | The root under which Merlin looks for `examples/`, `lib/` and `.env`. Set it when the package is installed away from its checkout. |
| `MERLIN_NUMERICS_DIR` | `$MERLIN_OUT_ROOT/numerics` | Where `merlin design import-numerics` keeps reference tables, one directory per digest. |
| `MERLIN_SESSION` | unset | A label of your choice, stored in the `owner` record of every run beside the user and host name. Without it the name of the directory in `TASK_DIR` is stored, when that variable is set. |

```sh
export MERLIN_OUT_ROOT=/data/merlin-out
merlin out du
```

The second command reports the sizes under `/data/merlin-out`.

## Variables that merlin setup reads

`merlin setup` copies the `.env` files of a configured checkout, links the shared cache and creates `.venv`. `merlin setup --help` lists its options.

| Variable | Meaning |
| --- | --- |
| `MERLIN_ENV_FROM` | The configured checkout to copy `.env` files from. Same as `--from`. |
| `MERLIN_ENV_CEILING` | Colon-separated directories. The search for a configured checkout near this one does not climb above them. |
| `MERLIN_EXT_SEARCH` | Colon-separated directories that are searched for a configured checkout after the nearby ones. |
| `MERLIN_VENV` | A virtual environment that already has Merlin's dependencies. `.venv` then becomes a thin layer over it and nothing is installed. |
| `MERLIN_UV` | Path of the `uv` executable when it is not on `PATH`. |
| `UV_CACHE_DIR`, `UV_LINK_MODE` | Passed to `uv`. Unset, they become the `uv/` folder of the cache and `hardlink`, so that an install costs megabytes. |

```console
$ merlin setup --dry-run
  source: none found (templates)
  write   .env: created from .env.example
warning: .env leaves unset: MERLIN_OUT_ROOT, MERLIN_CACHE, MERLIN_VENV, ...
(dry run: nothing written)
```

With no configured checkout in reach, setup falls back to the templates and names what you still have to fill in.

## Variables without effect

`MERLIN_SCHEMAS_DIR`, `MERLIN_CONTRACT_DIR`, `MERLIN_PROMPTS_DIR`, `MERLIN_BENCH_DIR`, `MERLIN_TARGETS_DIR` and `MERLIN_RUNTIME_DIR` are read by helpers in [paths.py](../../src/merlin/common/paths.py) that no command calls. Setting them changes nothing.

Next: [Variables for tools and toolchains](variables-for-tools-and-toolchains.md)
