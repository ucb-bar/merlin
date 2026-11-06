# Atlas split PR merge audit · 2026-11-06

This is a read-only audit of the published PRs plus local checks. No PR comment,
push, or merge was made. Local fixes preserve Nicolas's existing commits and
sit on top of them in a separate managed task branch.
Published PR metadata and head workflow runs were rechecked read-only on
2026-11-06 at 05:20 Pacific; both heads and targets remained as listed below.
Merlin #61's published `docs` and `pr-fast` head workflows still report
failure. No PR-triggered workflow run is reported for atlas-mlir #26's head.
The five Merlin fixes below remain **local only** under the user's explicit
no-push instruction; the published PR therefore does not contain them.

| PR | Target | Published head | Local result |
| --- | --- | --- | --- |
| [Merlin #61](https://github.com/ucb-bar/merlin/pull/61) | `feat/atlas-model-compilation` | `cc4f82c8b` | **Not merge ready**: published CI fails and inherited base gates also fail locally. |
| [atlas-mlir #26](https://github.com/ucb-bar/atlas-mlir/pull/26) | `handwritten-implementation` | `b2d9069` | Compiler code can be reviewed; local build and 152 CTest registrations pass. GitHub merge state remains blocked pending repository review or policy. |

The Merlin target branch contains `feat/atlas-attention-mlp-prototype` by Git
ancestry. #61 moves model-specific runtime, builders, fusion, tests, and
runbooks into `examples/atlas/model_bringup/`. #26 now contains compiler,
emitter, verifier, generic host ABI, and small tests. Its diff is **34 files,
+1,887/−94 lines**; it contains no model runtime or `atlas-kernels` submodule.
The 37,997 added lines in #61 largely reflect the faithful relocation. Keeping
the move identifiable makes later model-specific consolidation reviewable.

## Merlin #61

The local branch `codex/atlas-pr61-mergefix` starts at Nicolas's published
head. Five local commits repair the known new CI failures and two review issues
while retaining Nicolas's commits unchanged:

1. `d91be50b5` corrects retired `output/` documentation paths.
2. `adf467b4e` preserves identical moved source files in the incremental
   format gate.
3. `618f20957` keeps the relocation exception target owned, so the shared
   format gate remains generic.
4. `4f10efae4` documents the frozen relocation format pin.
5. `7d6f09f13` removes `git clone --shared` from the external-view builder and
   distinguishes the guide's historical 13/1,576 timing result from the
   retained 1,544/45 CFG-verifier gate reported by atlas-mlir #26.

The frozen manifest checks exact bytes against the PR head. **178 of 179**
relocated Python files remain byte identical; the one fixture edit removes an
author-specific checkout path. On the local head, formatting, structure,
artifact layout, target-name, regex, constants, local-path, overfit-register,
semantic-coverage, ratchet-shrink, anti-drift, and five-wheel distribution
ownership checks pass. The mutation-proof gate also passes with the CI-style
Python 3.13 environment. The optional research packages were installed for
the local downstream check; unresolved generated targets remain explicitly
unqualified by the semantic and mesh gates.

The documented `make view` path would have cloned the selected `atlas-kernels`
root with `--shared`, conflicting with this workspace's Git rules. The fifth
commit stages byte-checked files without a second checkout, checks the
canonical library revision on build and verify, and refuses view Git metadata.
An isolated three-owner fixture passed view construction, pin/inventory
verification, and tamper rejection. The incremental format gate passes. The
complete authenticated `make check` remains unrun here.

Three independent merge blockers remain visible after those fixes:

- `check_wiring.py` fails on **18 findings**: 15 unwired modules or symbols
  and three stale ratchet entries. The same output occurs at #61's target base
  `bf38644ee`; the ratchet disallows adding debt to silence the findings.
- `check_docs_freshness.py --ratchet --current-only` fails on **52 current
  documents**. None of the 52 documents, their stale referenced code paths,
  or the freshness ratchet changed in #61. This is inherited base debt, not a
  relocation change.
- The CI fast test command, reproduced with its Python 3.13 `uv sync
  --frozen --all-extras` environment, stops during collection because two
  inherited `merlin/tests/infra` modules import `torch`, which that environment
  does not install. A diagnostic run excluding only those two modules was
  interrupted after 11 minutes at 17% of the suite: **3,677 passed, 82
  skipped, 59 failed, 55 deselected**. Failures included analysis-worker
  fixtures, target experiment admission counts, and the wiring gate. The
  inspected failure modules and production paths are unchanged between the
  target base and the local #61 head. This partial run does not qualify the
  full CI gate; it shows more inherited base failures beyond collection.

The model bringup suite in #61 has additional authenticated fixtures and
source joins that are absent from the repositories. Nicolas's PR describes
four retained unavailable modules and reports its pure-move equivalence
receipts. Fresh full-model capture, QEMU, RTL, FireSim, and all strict moved
suite results have not been established by this local audit.

## atlas-mlir #26

The local `codex/atlas-pr26-mergefix` branch is exactly Nicolas's current
published head; it has no added commit. It builds 104 targets and passes all
**152/152 CTest registrations** with the pinned `npu_model` interpreter and
source. GitHub reports `mergeable=true`, but its merge state is blocked; a
reviewer is requested and no PR check run is reported. The local tests do not
replace hardware, full kit, or cross-repository execution qualification.

The code split is appropriate for review now. Landing #26 does not itself
create full-model semantic compilation: the current Gemma one-layer application
first refuses the source attention `tanh`, and π₀.₅'s isolated expert layer
first refuses its guarded additive-mask softmax maximum. Those are subsequent
compiler and numerical-policy tasks in Merlin and Atlas, with separate
measurement receipts.

## Merge decision

Review #26's compiler and generic ABI diff together with #61's relocation.
Resolve the inherited Merlin base gates through legitimate production wiring,
documentation reconciliation, and optional-test dependency handling; then
apply or adapt the five local #61 commits on top of Nicolas's history and run
the complete PR workflow. #26 still needs the repository's required review or
policy action. Neither PR has been pushed or commented on by this audit.
