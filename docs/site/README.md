# Build the Merlin documentation

The site uses [Zensical](https://zensical.org/docs/) and the same Markdown that readers see on GitHub. You need Python 3.11 or newer. From the repository root, install the site dependencies in a separate environment if you only want to preview the documentation.

```sh
uv venv out/docs-venv
uv pip install --python out/docs-venv/bin/python -r docs/site/requirements.txt
out/docs-venv/bin/python docs/site/build.py
out/docs-venv/bin/python -m http.server --bind 127.0.0.1 --directory out/pages 8000
```

Open [localhost:8000/merlin/](http://localhost:8000/merlin/). Rebuild after editing a page and refresh the browser. Each successful build replaces `out/pages/merlin/`.

## Add a guide

1. Write a Markdown file in the appropriate numbered chapter. Give it a descriptive first-level heading.
2. Add a numbered link under **Pages in reading order** in the chapter's README and link it from the [guide index](../README.md). The sidebar and previous and next links follow that order.
3. Use relative links to other pages, files and directories. The build points links to repository files outside the site at GitHub. It fails on missing files, missing chapter entries and Zensical warnings.
4. Run the build. For a new chapter or standalone page, add it to `navigation()` in [build.py](build.py).

[The landing page](index.md), [theme](merlin.css), [configuration](zensical.toml) and templates live here. The original [Merlin logo](../assets/merlin_transparent.png) comes from this repository at `f83f7d12da`. The [artwork terms](../../LICENSE) apply.

## Check examples and publish

The workflow runs `uv run examples/quickstart.py` on Linux and macOS. With the [CLI environment](../get-started.md#install-merlin) active, run the remaining example checks locally.

```sh
uv pip install -r docs/site/notebook-requirements.txt -e '.[test,float-reference]'
python docs/site/check_notebooks.py
python -m pytest -q tests/unit/test_quickstart.py tests/unit/contracts/test_design_language.py tests/unit/test_documentation_highlights.py
```

The notebook check validates every file in the [catalog](../../examples/tutorials/README.md) and runs the two Colab tutorials in fresh local kernels. To offer another notebook on Colab, test it in a clean CPU runtime, add its link to the catalog and list its filename in `CPU` in [check_notebooks.py](check_notebooks.py).

The [Pages workflow](../../.github/workflows/pages.yml) checks pull requests with read-only repository permissions. It deploys only on a push to `main` or a manual run on `main`. The repository's **Settings → Pages → Build and deployment** source must be **GitHub Actions**. Deployment replaces the site at [ucb-bar.github.io/merlin/](https://ucb-bar.github.io/merlin/).

## Typography

The site serves Latin WOFF2 files locally. The [font directory](../assets/fonts/) contains the original SIL Open Font License for each family. The files come from Fontsource packages `@fontsource/dm-serif-display` 6.0.1 for headings, `@fontsource/inter` 6.0.2 for text and `@fontsource/roboto-mono` 6.0.1 for code. Use language tags on fenced examples so that the site can distinguish commands, source code and output. Use `text` for plain output. The light theme follows the thesis listing palette. Violet marks keywords, navy marks operations, brick marks literals and green marks strings. Comments use the italic face.

## Highlighting a concept

The [site glossary](https://ucb-bar.github.io/merlin/docs/#glossary) explains the six highlight colors. [highlights.py](highlights.py) maps phrases, flags, function calls and configuration keys to the same roles. For example, `hardware description` and `--design` share a violet background. Use precise phrases and keep the meaning in the words so that the guide also works on GitHub.

Write `**convolution**` or `` **`--design`** `` in the Markdown. GitHub displays bold text and the site colors recognized terms. Leave repeated mentions plain. Aim for one key phrase per section. The site explains the colors used on each page beside the first example. In a code block it colors the first matching token for up to three distinct roles. Links, headings, string values and comments keep their own styles.
