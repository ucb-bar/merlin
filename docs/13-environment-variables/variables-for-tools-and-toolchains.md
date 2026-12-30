# Variables for tools and toolchains

Merlin calls compilers, **RTL tools** and provers that you install yourself. After this page you can point Merlin at each of them.

## One executable

`MERLIN_<TOOL>` names one executable. The name is the tool name in upper case with `_` for `-`:

```sh
export MERLIN_LLVM_OBJDUMP=/opt/llvm/bin/llvm-objdump
export MERLIN_FIRTOOL=/opt/circt/bin/firtool
```

Merlin looks for a tool in this order:

1. the option of the command, where it has one (`merlin circt extract --firtool`),
2. `MERLIN_<TOOL>`,
3. for the LLVM tools that compile and grade programs: `$LLVM_BIN`, then `$MERLIN_MLIR_INSTALL/bin`,
4. `PATH`.

The names Merlin reads are `MERLIN_MLIR_OPT`, `MERLIN_MLIR_TRANSLATE`, `MERLIN_OPT`, `MERLIN_LLC`, `MERLIN_LLVM_OBJDUMP`, `MERLIN_LLVM_NM`, `MERLIN_FIRTOOL` and `MERLIN_CIRCT_OPT`. A tool that is missing is named in the error together with its variable.

`MERLIN_CLANG`, `MERLIN_CLANG_INSTALL` and `MERLIN_OBJDUMP` are not read by Merlin itself. They are passed on to the **compiler under test**, and the paths they hold are readable in its sandbox.

## Toolchains

| Variable | Meaning |
| --- | --- |
| `MERLIN_MLIR_INSTALL` | The LLVM and MLIR install that `third_party/build-llvm.sh` builds. Tools come from its `bin/`, and its `lib/cmake/mlir` serves as `MLIR_DIR`. |
| `LLVM_BIN` | A folder of LLVM tools, used in place of `$MERLIN_MLIR_INSTALL/bin`. |
| `MLIR_DIR` | MLIR's CMake package, for the C++ projects Merlin builds, when it is not inside `MERLIN_MLIR_INSTALL`. |
| `MERLIN_EXT_CHIPYARD` | A Chipyard checkout. Merlin takes the RISC-V compiler from its `.conda-env/riscv-tools/bin` and the startup code from its `riscv-tests`. |
| `RISCV` | A RISC-V toolchain root. Its `bin/` is tried before the one inside Chipyard. |
| `MERLIN_M2M_DIR` | The model2MLIR checkout, relative to the repository. Default: the submodule `third_party/model2MLIR`, once initialized. |
| `MERLIN_LEAN_PROJECT` | A LeanMLIR checkout for the proofs of `merlin oot`. Same as `--lean-project`. |
| `MERLIN_LAKE` | The `lake` executable. Default: `lake` on `PATH`. |
| `MERLIN_Z3` | A `z3` executable. A generated proof suite then also checks its finite arithmetic step with it. |
| `CODEX_HOME` | The Codex configuration folder (default `~/.codex`). Merlin hides the credentials and transcripts in it from a compiler author. |
| `CLAUDE_CONFIG_DIR` | The Claude Code configuration folder (default `~/.claude`). Merlin hides the credentials and transcripts in it from a compiler author. |

An [OOT compiler](../10-run-programs/configure-the-host-code-build.md#your-own-toolchain) can bring its own toolchain in place of Chipyard's.

## Inputs that belong to one design

The upper-case name of the design directory forms the variable. A design's **`.env`** file is the natural place for them.

| Variable | Meaning |
| --- | --- |
| `MERLIN_<DESIGN>_FIR` | Elaborated FIRRTL of the design, the input of `merlin circt extract`. |
| `MERLIN_<DESIGN>_GENERIC_HW` | The same design as generic HW MLIR, when no FIRRTL is at hand. |
| `MERLIN_<DESIGN>_SOURCE_ROOT` | The checkout the FIRRTL was elaborated from. Source lines of a fact are resolved against it. |
| `MERLIN_CIRCT_INPUT` | `auto`, `fir` or `hw`: which of the two inputs to use. `MERLIN_TUTORIAL_CIRCT_INPUT` is read as a second name for it. |
| `MERLIN_<DESIGN>_FACTS` | The directory of extracted facts of this design. |
| `MERLIN_DESIGN_SPEC` | The `spec/` directory of the design. A generated test suite reads it to repeat its checks against the design. |
| `MERLIN_CIRCT_FACTS` | The parent of all facts directories. Default: `tools/circt/` in the output tree. |
| `MERLIN_RTL_FACTS` | The facts file a check or a study reads. Same as `--facts`. |
| `MERLIN_<DESIGN>_OOT_SOURCE` | A finished compiler for the design, relative to the repository. Default: a sibling checkout named `<design>-mlir`. Merlin hides it from a compiler author. |

```console
$ merlin circt extract --help
```

prints the options that take the same paths on the command line.

Next: [Variables for simulators](variables-for-simulators.md)
