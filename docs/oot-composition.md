# Composing out-of-tree compilers: a base and the SoCs built on it

Many targets share a core and differ in their accelerators. Chipyard SoCs pair RVV cores (Saturn) with matrix units: iris adds Saturn's VME, kodiak adds an outer-product unit, and the same pattern fits Gemmini. In Merlin each such target is a compiler repository in the [`merlin.oot.v1`](oot-repository-format.md) layout. An SoC repository *extends* a base repository instead of copying it.

## How the repositories are organized

```
rvv-mlir/                          the base: a complete compiler for RVV cores
  merlin-oot.json                  kind compiler; levels rvv_vector -> rvv_isa; units: rvv;
                                   operations: rvv.matmul_i8, rvv.bias_add_i32, ...
  dialect/vector/  dialect/isa/
  conversion/input_to_vector/  vector_to_isa/  isa_to_llvm/
  global-opt/  tools/  tests/  experiment/

saturn-gemmini-mlir/               the SoC: RVV cores + a Gemmini matrix unit
  merlin-oot.json                  extends rvv (commit + tree_sha256); units: gemmini;
                                   operations: saturn_gemmini.matmul_i8 (add, on gemmini)
  base/rvv-mlir/                   the base, vendored and pinned (a git submodule works too); never edited here
  dialect/matrix/                  only what the SoC adds
  conversion/input_to_matrix/      claims its operations first
  conversion/matrix_to_llvm/       finishes them after the base's chain
  global-opt/  tools/  tests/  experiment/
```

`merlin oot check saturn-gemmini-mlir` prints the composed chain and who owns each operation:

```
chain: input -> matrix -> vector -> isa -> llvm
  rvv.bias_add_i32                     rvv
  rvv.matmul_i8                        rvv
  saturn_gemmini.matmul_i8             saturn_gemmini
```

| Rule | Checked by |
| --- | --- |
| The base is exactly what `extends` pins: its commit (git checkout or `SOURCE.json`) and its content digest | `merlin oot check` (an edited base is an error) |
| An extension claims operations only on units it declares, with `add`, `replace` (`replaces`), `alternative` (`alongside`) or `disable` (`disables` + `reason`) | `merlin oot check` |
| Every operation ends with exactly one owner (two for an alternative); unclaimed base operations stay with the base | `merlin oot check` (resolved in Merlin, not by the repositories) |
| Dialect level names are unique across the composition | `merlin oot check` |
| Programs pass through every level of both repositories, and the final IR is fully lowered | `merlin oot probe` |
| The composed output computes the right numbers on the SoC: the extension's last conversion generates the artifact (`emit`) for the whole composed program | `merlin oot run` (Spike `--extension=<target>`, or the SoC's Verilator simulation via `$MERLIN_<TARGET>_VERILATOR`) |
| C++ extensions build their base with `add_subdirectory` and link its dialects and passes into `<soc>-opt` | integration test (`tests/integration/oot`) |

A base may itself extend another base. A repository may also be a declared kernel library (`"kind": "kernels"`, a list of kernels with their units and ABIs). That's allowed, but it's not the default: experiments generate compilers whose dialects connect to Merlin's input.

## Building an SoC compiler on a base

1. **Have a base.** Any repository in the layout works: one an agent generated, or an existing one. A run config with `"loop": "compiler"` and an `oot` section builds a base from a scaffold:

   ```json
   {"name": "oot-rvv", "loop": "compiler", "oot": {"target": "rvv", "flavor": "xdsl", "levels": ["vector", "isa"]},
    "task": {"prompt_file": "task.md", "tools": ["oot"]}, "...": "grader, budget, codex as for any run"}
   ```

   Every graded round is committed, and the result is tagged `version-<n>` in `<run_dir>/oot.git`. A base should declare `accepts`, `units` and the `operations` it lowers, so extensions can claim or replace them.

2. **Build the SoC on top.** Add `extends` to the SoC run's `oot` section:

   ```json
   "oot": {"target": "saturn_gemmini", "flavor": "xdsl", "levels": ["matrix"], "unit": "gemmini",
           "extends": {"from": "<base run dir or git repository>", "ref": "version-2"}}
   ```

   The architect vendors that version pinned at `base/rvv-mlir/`, scaffolds the SoC repository with one unit and one claimed operation, and the author adds only the SoC's levels and conversions. Without `ref`, the base's latest version is used.

3. **Or start by hand:**

   ```sh
   python -m merlin.oot new saturn-gemmini-mlir --target saturn_gemmini --flavor xdsl --levels matrix --unit gemmini --extends path/to/rvv-mlir
   ```

4. **Publish:** `python -m merlin.oot export <run_dir> <dest>` gives a normal repository with every round and version.

Each version records in `experiment/reproduce.json` the base it was built on (source, ref, commit), next to the model, effort, budget and repository commits. `tests/unit/oot/test_oot_composition.py`, `tests/unit/agent/test_agent_compiler.py` and `tests/integration/oot/test_oot_live.py` exercise all of this, including a C++ base and extension built together.

## Relation to iris and kodiak

The `handwritten-implementation` branches of rvv-mlir, iris-mlir and kodiak-mlir compose the same way through `backend.toml` (`merlin.backend_composition.v1`): `base_target`, operations with `add`/`replace`/`alternative`/`disable`, and an RVV submodule pinned by commit. Two things differ:

- **Ownership:** there it was validated by a Merlin function that no longer exists under the name the repositories import. Here Merlin resolves it in core.
- **What gets composed:** those repositories compose kernel routes over prepared linalg and define no dialects. Here each layer contributes dialect levels to one chain.
