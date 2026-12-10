# PR hand-off

Open the PRs in this order, so each body can reference the earlier numbers.

| # | Repo | Head branch | Commits | Body | Open as |
|---|---|---|---|---|---|
| 1 | ucb-bar/MxGen ← grammy117/MxGen | `fix/product-exponent-wrap` | 2adf08e test, f9fc0e9 fix | `mxgen-pr1-product-exponent-wrap.md` | **opened: ucb-bar/MxGen#3** |
| 2 | ucb-bar/MxGen ← grammy117/MxGen | `fix/product-top-binade` (stacked on 1) | b51b450 test, 4a47327 fix | `mxgen-pr2-product-top-binade.md` | draft |
| 3 | ucb-bar/gemmini ← grammy117/gemmini | `mxgen-product-exponent-wrap` | 446eda3 (`.gitmodules` URL + gitlink → f9fc0e9) | `gemmini-pr1-product-exponent-wrap.md` | draft |
| 4 | ucb-bar/gemmini ← grammy117/gemmini | `mxgen-product-top-binade` (stacked on 3) | a74a9f4 (gitlink → 4a47327) | `gemmini-pr2-product-top-binade.md` | draft |

Compare URLs:
1. https://github.com/ucb-bar/MxGen/compare/main...grammy117:MxGen:fix/product-exponent-wrap?expand=1
2. https://github.com/ucb-bar/MxGen/compare/main...grammy117:MxGen:fix/product-top-binade?expand=1
3. https://github.com/ucb-bar/gemmini/compare/master...grammy117:gemmini:mxgen-product-exponent-wrap?expand=1
4. https://github.com/ucb-bar/gemmini/compare/master...grammy117:gemmini:mxgen-product-top-binade?expand=1

In each body:
- The first line is the title.
- Everything above the `---` line (the title, then the base/head and draft notes) is for you. Paste only what is below it.
- For a draft, use the arrow on the green button and pick **Create draft pull request**.

Placeholders, filled as the numbers come in:

| Placeholder | In | Filled with |
|---|---|---|
| `ucb-bar/MxGen#⟨PR 2⟩` | `gemmini-pr2-product-top-binade.md` | MxGen PR 2's number |
| `#⟨gemmini PR 1⟩` | `gemmini-pr2-product-top-binade.md` | gemmini PR 1's number |

MxGen PR 1 is ucb-bar/MxGen#3 (head f9fc0e9, checked with `git ls-remote origin refs/pull/3/head`). `#3` is already filled in `mxgen-pr2-product-top-binade.md` and `gemmini-pr1-product-exponent-wrap.md`, which have no placeholders left.

After the MxGen PRs merge, move the gemmini `.gitmodules` URL for `mxgen` back to `ucb-bar/MxGen` and the gitlink to the merged commit.

## Verified before hand-off (2026-12-09)

- Fork heads: grammy117/MxGen `fix/product-exponent-wrap` = f9fc0e9 and `fix/product-top-binade` = 4a47327; grammy117/gemmini `mxgen-product-exponent-wrap` = 446eda3 and `mxgen-product-top-binade` = a74a9f4. ucb-bar/MxGen `main` is still 51d37b79.
- gemmini gitlinks: master 27e74cd9 → 51d37b79, 446eda3 → f9fc0e9, a74a9f4 → 4a47327. a74a9f4 differs from master only in `.gitmodules` and `mxgen`.
- Every markdown table in the bodies has consistent columns.
- The spec results in the MxGen bodies match `recreate/logs/pr-c1.log`–`pr-c4.log`.
