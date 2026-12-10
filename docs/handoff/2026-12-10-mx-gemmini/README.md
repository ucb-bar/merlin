# MX-Gemmini bring-up: status and handoff (2026-12-10)

Written for: coding agents taking over parts of this work, one task each. You have not seen the earlier sessions. Everything you need is in this folder, the branches linked below, and public GitHub.

Each task under [`tasks/`](tasks/) is a self-contained brief: start with your task's file, then come back here for shared context. Facts are dated. Upstream moves often, so recheck the tip before you rely on a line number.

## 1. The request

On 2026-12-08 the lab lead asked Graham (MX-Gemmini) and Jeremy (Atlas) to bring up one small case per target on Merlin's `refactor/incremental-migration` branch, before generating anything at scale.

- Start from tutorial notebooks `examples/tutorials/02-experiment-prep` and `04-fusion-and-dispatches`. Gemmini already works end to end and is the reference.
- For each target, produce:
    - fusion and dispatch candidates;
    - test generation (all capsules worth testing);
    - RTL facts extraction;
    - OOT template generation, including the dialect, from the spec's declared semantics.
- **MX-Gemmini:** get one block-scaled projection passing against a BF16 reference. The starting points are:
    - `examples/designs/mx_gemmini/spec/nums.py` and `sw.py`;
    - `include/MxGemmini/MxOps.td` in [ucb-bar/mx-gemmini-mlir `handwritten-implementation`](https://github.com/ucb-bar/mx-gemmini-mlir/tree/handwritten-implementation);
    - [ucb-bar/npu-exploration](https://github.com/ucb-bar/npu-exploration).
- **Frontend:** every format the MX spec declares must survive capture and conversion, FP4 and FP6 first. Code: model2MLIR `m2m/ir/types/` and `m2m/ir/import_fx.py`.
- **Overall goals:**
    - generate the dialect from the spec's declared semantics;
    - get every legal fusion and dispatch choice per workload;
    - generate tests with independent goldens.
    - Code: `src/merlin/testgen/` and `src/merlin/compiler/discovery/`. The lead also suggested e-graphs.
- **Start small:** one first-example set per target before generating everything. It contains a basic case per mapping, a tail tile, a numerical boundary, and one fusion to accept and one to reject.

## 2. Status at a glance

One earlier session (2026-12-08 to 12-09, starting from Merlin `33f223214`) did most of the work. Since then:
- upstream Merlin moved twice (`4eccd533a`, then `c15f18b4c`);
- model2MLIR moved to `76246dc`;
- two MxGen RTL fixes from that work were merged.

| Task | Done in the first session | Changed since | Status now | Brief |
|---|---|---|---|---|
| Block-scaled projection vs BF16 reference | Exact MX golden. The 64×512 `query_projection` output matches an independent evaluator and npu-exploration's hardware model on all 32,768 values. | Upstream renamed spec keys and split MX into 3 mappings. On `c15f18b4c`: 10 tests fail, 2 error. Upstream `design generate` still refuses MX. | Done, needs port | [T1](tasks/T1-mx-golden-port.md) |
| MX formats survive capture and conversion | FP4, FP6, E5M2 and E8M0 keep their types and round-trip bit-exact through model2MLIR conversion. A Merlin intake patch was written but not applied. | model2MLIR added no FP4/FP6 support of its own; 2 files conflict. The Merlin patch still applies. Merlin now declares FP4 and FP6 mappings. | Partial | [T2](tasks/T2-mx-formats-frontend.md) |
| Dialect generated from the spec | FP8 tile op generated from the spec; `oot check` passed. | `4eccd533a` generates MX tile ops (FP8, packed FP4/FP6) itself. Our branch conflicts in every file. | Replaced upstream | [T3](tasks/T3-mx-dialect-verify.md) |
| Legal fusion and dispatch choices | Traced why every MX site stays on the host; wrote three float-dispatch options. | Nothing relevant changed. | Not started | [T4](tasks/T4-fusion-dispatch.md) |
| Tests, goldens and first examples | MX: basic case and numerical boundaries pass; the K=48 tail is refused by the spec. Capsules emit only the supplied program. Gemmini and Atlas MXU0 have all five kinds. | Upstream added a workload corpus and `design contraction-case`, whose MX path needs a support package that is not public. | Partial | [T5](tasks/T5-mx-tests-first-examples.md) |
| RTL facts | CIRCT 1.75 + Chipyard 1.14 on the lab VM. At `33f223214`, MX decoded 41 of 42 instructions and passed 3 of 4 facts tests. | `4eccd533a` reworked facts comparison; there, 2 of 6 MX facts tests fail on the VPU build (S6). | Partial | [T6](tasks/T6-merlin-consistency-checks.md) |
| RTL numerics bugs (MxGen) | Found the product-exponent wrap and the 256–448 saturation by simulating every code pair. | MxGen #3 and #4 merged 2026-12-10; MxGen main is `0fe52bc6`. gemmini master still pins `51d37b79`. | Partial | [T7](tasks/T7-gemmini-mxgen-bump.md) |
| Spec text and pins | Found P1–P7: wrong or stale spec text, stale pins, a missing quality bound. | `4eccd533a` fixed some (product floor, domains, structured policy). | Open | [T8](tasks/T8-spec-text-and-pins.md) |
| Other RTL reports | Found R3, R4, R7, R10 in gemmini-mx. | No change. | Open | [T9](tasks/T9-rtl-reports.md) |
| Atlas (Jeremy) | MXU0 first-case matrix: 14 pass + 1 expected failure (MXU1). OOT scaffold fix. | The code applies at `c15f18b4c`; 2 notebooks conflict (those edits were accidental and are not on the branch). | Partial | [T10](tasks/T10-atlas-first-case.md) |

### Dependencies between tasks

- T1 before T3 (the cross-check needs the golden) and before T5 (the first examples live in T1's tests).
- T4 before T5's fusion accept/reject cases.
- T7's RTL change decides one threshold in T1, T3 and T8 (FP8 and FP6 product saturation).
- T8 needs the spec author. T4's MX device dispatch needs the lead (section 6).

## 3. Updates since the first session

| Date (UTC) | Change | Effect |
|---|---|---|
| 2026-12-10 08:07 | [MxGen #3](https://github.com/ucb-bar/MxGen/pull/3) (product-exponent wrap fix) and [#4](https://github.com/ucb-bar/MxGen/pull/4) (keep products in [256, 448] finite) merged. MxGen `main` = `0fe52bc6`, the same tree as fork commit `4a47327`. | R1 and R2 fixed in MxGen. gemmini master `27e74cd9` still pins `51d37b79`, so pinned hardware has both bugs. The maintainers chose to change the RTL (fix B), not the models. |
| 2026-12-10 05:15 | Merlin `c15f18b4c`: xDSL 0.75 and LLVM main, native-verification fixes, model2MLIR pin moved to `76246dc`. | Touches only `compiler/discovery/dispatch_proof.py` (2 lines) and `verification/native.py` in MX-relevant code. Needs Python ≥ 3.11 and xDSL 0.75. |
| 2026-12-09 22:11 | model2MLIR `76246dc` (8 commits past `cbf13a4`): xDSL 0.75, quantization lineage export, int8 conversion-tag fix. | No FP4/FP6 support of its own. `wip/mx-formats` conflicts in `m2m/ir/types/float8.py` (one docstring line) and `docs/bundle-contract.md`. |
| 2026-12-09 09:03 | Merlin `4eccd533a` (9 commits past `33f223214`). | The MX dialect branch is superseded and the MX golden no longer reads the spec. Some spec questions are settled by declared domains. |

The `4eccd533a` commits added:
- a structured MX reduction policy in the spec;
- three MX mappings: `projection` (FP8, tile 16×16×16), `matmul_fp4` and `matmul_fp6_lut` (tile 32×32×32);
- `contracts/numerics/mx_block.py` behind the generated tile ops;
- a workload test corpus (+2.2k lines in `testgen/workload/`);
- `merlin design contraction-case`;
- notebooks 02a, 02b and 02c;
- RTL facts comparison.

## 4. Branches

None of these is meant to merge as is. Each WIP branch sits on its original base, so you can see exactly what was done and tested; porting is the task.

| Branch | Commit | Base | Contents | At current upstream |
|---|---|---|---|---|
| [ucb-bar/merlin `wip/float-reference`](https://github.com/ucb-bar/merlin/tree/wip/float-reference) | [`1d6fa7d32`](https://github.com/ucb-bar/merlin/commit/1d6fa7d32ec93cf2e1e244cab981c8694bc46657) | `33f223214` | MX block-scaled golden and first-example suite (T1) | Code applies; 2 docs conflict; 10 tests fail, 2 error |
| [grammy117/model2MLIR `wip/mx-formats`](https://github.com/grammy117/model2MLIR/tree/wip/mx-formats) | [`d3df99a`](https://github.com/grammy117/model2MLIR/commit/d3df99afe99a19ae808e06365481dbf5e268756b) | `cbf13a4` | FP4/FP6/E5M2/E8M0 through conversion (T2) | Conflicts in 2 files at `76246dc` |
| [ucb-bar/merlin `wip/atlas-first-case`](https://github.com/ucb-bar/merlin/tree/wip/atlas-first-case) | [`a64eafee8`](https://github.com/ucb-bar/merlin/commit/a64eafee8fe78e82b193ddc5a1a7fe6eb6d0dee4) | `33f223214` | Atlas MXU0 first cases, scaffold fix (T10) | Applies |
| [ucb-bar/merlin `wip/mx-gemmini-first-case`](https://github.com/ucb-bar/merlin/tree/wip/mx-gemmini-first-case) | [`40b45ee42`](https://github.com/ucb-bar/merlin/commit/40b45ee42d1934f80fd35260e4c0cbf7f7c5a9a2) | `33f223214` | Superseded MX tile op; reference only (T3) | Conflicts everywhere; do not port |
| [ucb-bar/merlin `handoff/mx-gemmini-2026-12-10`](https://github.com/ucb-bar/merlin/tree/handoff/mx-gemmini-2026-12-10) | (this folder) | `c15f18b4c` | This handoff and the first session's records | n/a |

Related public branches:
- MxGen fixes, merged: [grammy117/MxGen `fix/product-exponent-wrap`](https://github.com/grammy117/MxGen/tree/fix/product-exponent-wrap) and [`fix/product-top-binade`](https://github.com/grammy117/MxGen/tree/fix/product-top-binade).
- gemmini bump branches, not yet opened as PRs: [grammy117/gemmini `mxgen-product-exponent-wrap`](https://github.com/grammy117/gemmini/tree/mxgen-product-exponent-wrap) and [`mxgen-product-top-binade`](https://github.com/grammy117/gemmini/tree/mxgen-product-top-binade).

Upstream commits:
- Merlin [`refactor/incremental-migration`](https://github.com/ucb-bar/merlin/tree/refactor/incremental-migration): `c15f18b4c` (2026-12-09 21:15 PST).
- model2MLIR [`refactor/incremental-migration`](https://github.com/ucb-bar/model2MLIR/tree/refactor/incremental-migration): `76246dc` (Merlin's pin).
- gemmini [`master`](https://github.com/ucb-bar/gemmini) `27e74cd9`, and MX branch [`gemmini-mx-cleanup`](https://github.com/ucb-bar/gemmini/tree/gemmini-mx-cleanup) `28009625`.
- [MxGen `main`](https://github.com/ucb-bar/MxGen) `0fe52bc6`.

## 5. What is in this folder

| Path | What it is |
|---|---|
| `tasks/T1…T10` | One brief per task |
| `first-session/STATUS-20261208.md` | The first session's status per target, with integration cross-checks |
| `first-session/WRITEUP-testgen-discovery.md` | How spec → `Design` → dialect, discovery and testgen connect; the Gemmini first-example set (read §0–§2 first) |
| `first-session/DECISIONS-20261209.md` | RTL answers (lane-sum rounding, E4M3 0x7F, Atlas exponent 15), MX config advice, float-dispatch options (§5). Where it disagrees with `findings/`, `findings/` wins |
| `first-session/findings/RTL-mx-gemmini.md` | R1–R10: gemmini-mx and MxGen RTL findings |
| `first-session/findings/MERLIN-structural.md` | S1–S6: Merlin code findings, with suggested fixes |
| `first-session/findings/MERLIN-spec-isa.md` | P1–P7: spec and ISA text findings |
| `first-session/findings/evidence/` | Probe programs and logs behind the findings (e.g. `float_and_int_matmul.mlir`) |
| `first-session/BUG-mxgen-product-exponent-wrap.md` | The bug report behind MxGen #3 and #4 |
| `first-session/rtl-numerics/` | RTL numerics evidence; `product-wrap/` has the chiseltest sweep sources, Spike comparison and logs (the 11 MB `master-27e74cd9/` re-run was left out) |
| `first-session/mx-tile-vs-golden-cross.py` | Per-element cross-check of the MX tile op against the golden (from a tree with both WIP diffs) |
| `model2mlir-mx-formats/merlin-minimal.diff` | The ~110-line Merlin intake patch for the new formats (`git apply -p0` inside `src/`) |
| `model2mlir-mx-formats/probes/`, `inspect/` | Probe scripts and a frontend inspection report. Reference only: the probes import a helper that no longer exists |
| `gemmini-prs/` | PR bodies for the MxGen and gemmini PRs. The MxGen ones are merged; the gemmini ones need updating (T7) |

Paths inside the first-session documents point at the lab VM (`/scratch/grammy/blast/...`, Merlin checkout `merlin-incremental-migration`, its `out/` directory). Those locations are not reachable from outside; the files that matter are copied here. Line numbers in them are from the commit each document names, usually `33f223214` or `4eccd533a`.

## 6. Questions waiting on people

| For | Question | Blocks |
|---|---|---|
| Lead | Where does the newer `mx_gemmini_support` live? Upstream imports `mx_gemmini_support.tile_reference`, `merlin_operands`, `mxquant_source` and `prep_oot` from a sibling `../mx-gemmini-mlir` checkout. None of the 11 public ucb-bar/mx-gemmini-mlir branches has them (checked 2026-12-10). The same route needs an MXQuant archive (`MERLIN_PREP_MXQ`, default `out/tutorials/prep-dependencies/mxquant-47f6ba3.tar.gz`). | T5 (upstream's MX golden route, notebooks 02a/02b), S5 reachability |
| Lead | Float dispatch policy. May float regions go to the device? Who opts in? Which quality bound applies (`quality_bound` is still unresolved, P7)? | T4 (MX device dispatch) |
| Spec author | Reword the MX reduction text (P1) and product rule (P2), re-pin hardware and host ABI (P3, P4), and gate `VPU_EXEC` on a VPU (P5). | T8 |
| Atlas spec author / Jeremy | Is MXU0 exponent 15 admitted (P6)? | T10, T8 |

## 7. Environment

- **Merlin at `c15f18b4c`:** Python ≥ 3.11 and xDSL 0.75.0. Install with `pip install -e '.[test,float-reference]'`; T1 needs `ml_dtypes`.
    - The WIP branches at `33f223214` were run with xDSL 0.72 and Python 3.12.
- **model2MLIR:** a separate venv with torch 2.10 (CPU), torchao 0.16 and the xDSL version its tip pins.
    - Merlin finds it through `MERLIN_M2M_DIR` and `MERLIN_TUTORIAL_M2M_PYTHON` in a root `.env`; see `.env.example`.
- **RTL facts:** generating them needs Chipyard 1.14.0, CIRCT firtool 1.75.0 and sbt; T6 has details. Merlin reads facts from `MERLIN_GEMMINI_FACTS`, `MERLIN_GEMMINI_MX_FACTS`, `MERLIN_ATLAS_FACTS` and `MERLIN_CIRCT_FACTS`.
- **Unit baseline at `33f223214`:** 2,754 pass and 1 known failure (`test_doctor_checks_the_local_mechanisms`).
    - Tests that make temporary directories fail when `TMPDIR` is inside a git checkout, so set `TMPDIR` outside the repo.
- **Commands behind the results:**

```
merlin design export examples/designs/mx_gemmini/spec/public --out <spec>
merlin design generate <spec> --case query_projection --out <golden>     # T1
merlin design capsules ... --program <golden>/program.mlir                 # T5
merlin design candidates <spec views> <program.mlir>                       # T4 (S1 evidence)
PYTHONPATH=src python -m pytest tests/unit/verification/test_block_scaled_golden.py tests/unit/contracts/test_design.py
python -m pytest tests/test_mx_formats.py                                  # in model2MLIR
```

## 8. Rules

- Commit messages use `type(scope): summary`. Add no co-author or session trailers (both repos' `AGENTS.md`). Commit as Graham Anderson.
- Don't push, merge, open a PR or file an issue without Graham's approval. Name the exact branch and remote when you ask.
- Don't delete remote branches.
- Recheck the upstream tip before citing a line number or calling an item open.
- Settle limits and follow-ups with code or measurements, not speculative lists. Merlin-core changes stay backend-agnostic: no MX- or Atlas-specific logic in core paths unless it is driven by the design spec.
- Goldens must stay independent of the compiler: `merlin.verification` never imports `merlin.compiler`. Don't build a golden from the same code that defines the dialect semantics (`contracts/numerics/mx_block.py`); that makes the check circular.
- In PR and issue text, explain each term inline where it first appears, and use no notation or glossary tables.
- On the shared lab VM (a26), cap parallel jobs and threads at about 4, check load first, and stop any background job you start.
