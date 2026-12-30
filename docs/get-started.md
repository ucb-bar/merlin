# Run Merlin on the CPU

Can you move a **convolution** from an accelerator to the CPU without changing the model’s answer? Merlin checks both versions of a bundled INT8 model on your CPU. No accelerator, simulator, PyTorch or LLVM installation is required.

**In a browser** · [Open the exercise in Google Colab](https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/00-placement.ipynb). Sign in, connect to a CPU runtime and choose **Runtime → Run all**. The first cell installs Merlin. Skip to [what changed](#what-changed) when the cells finish.

**In a terminal** · If you already have the repository and [uv](https://docs.astral.sh/uv/getting-started/installation/), run this from the repository root.

```sh
uv run examples/quickstart.py
```

Already ran it? [Compare the two placements](#what-changed).

## Start from scratch

| Your machine | Where to run the commands |
| --- | --- |
| Linux | Open a terminal. |
| macOS | Open Terminal. If prompted for command line tools when you run Git, install them first. |
| Windows | Open Ubuntu in [Windows Subsystem for Linux](https://learn.microsoft.com/windows/wsl/install). Use its Linux terminal and home directory for every step. |
| Chromebook, tablet or managed computer | Use the [Colab notebook](https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/00-placement.ipynb) if you can’t install tools. |

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Git](https://git-scm.com/downloads). Open a new terminal and run the following commands. The first run needs internet access. uv finds or downloads Python 3.12 and sets up the [example](../examples/quickstart.py) in an isolated environment.

```sh
git clone --depth 1 https://github.com/ucb-bar/merlin.git
cd merlin
uv run examples/quickstart.py
```

**Without Git**, [download the source ZIP](https://github.com/ucb-bar/merlin/archive/refs/heads/main.zip), extract it and open a terminal in the folder containing `pyproject.toml`. Run `uv run examples/quickstart.py` there.

**Without uv**, use [Python and pip](#use-python-and-pip) below.

## What changed?

The terminal prints a comparison followed by the directory containing your files. The notebook shows the same placements in successive cells.

```text
Operation   Default   With the plan
matmul_0    gemmini   host
matmul_1    gemmini   gemmini
matmul_2    gemmini   gemmini

Both placements matched the original program bit for bit.
```

Read across the first row. Merlin can implement the convolution as a matrix product, so it appears as `matmul_0`. By default Merlin assigns it to [Gemmini](../examples/designs/gemmini/README.md), the accelerator described in the example. The second run uses a **plan** that asks the **host CPU** to do that work. The other matrix products stay on Gemmini.

The final line means the CPU interpreter checked both versions against the original program on the supplied inputs. To measure speed you would also need a [backend compiler](07-out-of-tree-compilers/README.md) and a [runtime](10-run-programs/README.md).

## Try another placement

In Colab, find **Make one change**. Change `on_host` to `["matmul_0", "matmul_1"]` and rerun that cell. Which operation still goes to Gemmini?

In your terminal, try the same change with the command below. If you used pip, replace `uv run` with `python`.

```sh
uv run examples/quickstart.py --host matmul_0 matmul_1
```

Only `matmul_2` should remain on Gemmini. Open `out/scratch/merlin-first-run/` to compare the default and changed programs side by side. The quickstart rewrites these files when you rerun it.

| File under `default/forward/` or `host/forward/` | What to find |
| --- | --- |
| `placement.json` | Search for `matmul_0`. Compare `placed`, then read `why` and `alternatives`. |
| `interface.mlir` | Search for `merlin.placement` to see which computations became device calls. |
| `lowering.json` | Look under `check` → `final` for `outputs_bit_exact`. |

To change the plan yourself, [install the CLI](#install-merlin) and follow [Steer lowering with a plan](05-lower-a-program/steer-lowering-with-a-plan.md).

## Install Merlin

For the rest of the guides, create a local environment in the repository root. This gives you the `merlin` command and the test dependencies. Choose one installation method. Skip this step if you only want to run the quickstart.

### Use uv

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[test]'
```

### Use Python and pip

Use Python 3.11 or newer with the `venv` module and pip. The following commands also run the quickstart without uv.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python examples/quickstart.py
```

### Run the compiler directly

Once you have activated the environment, inspect the **hardware description**. Look for `"target": "gemmini"` near the top of the JSON.

```sh
merlin design inspect examples/designs/gemmini/spec
```

The [captured model](../tests/fixtures/frontend/int8/bundle.json) contains a program called `forward`. Run the default placement with the two options below.

- **`--design`** points to the hardware description. Merlin uses it to decide which operations Gemmini can run.
- **`--check each`** checks intermediate transformations and the final program against the original on the bundled inputs.

```sh
merlin lower tests/fixtures/frontend/int8 \
  --design examples/designs/gemmini/spec \
  --check each --out out/scratch/merlin-cli
```

Look for `bit-exact` in the summary. Open `out/scratch/merlin-cli/forward/placement.json` to compare this run with the default placement above.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| `uv: command not found` | Reopen your terminal after installing uv, or [use pip](#use-python-and-pip). |
| `examples/quickstart.py` is missing | Check that `ls` shows `pyproject.toml`, `examples` and `tests`. If your checkout predates the example, use the latest source ZIP. |
| `No module named fcntl` on Windows | Switch to Ubuntu in WSL or use Colab. Native Windows Python lacks the Unix file-locking module. |
| `merlin: command not found` | The one-command run uses a private environment. [Install the CLI](#install-merlin) once, then run `source .venv/bin/activate` in each new terminal. |
| Colab cannot connect | Check that you’re signed in and can start a CPU runtime. If your account restricts Colab, use the local commands. |

## Where to go next

- [See how Merlin turns a model into device calls](how-merlin-works.md).
- [Read the placed MLIR](05-lower-a-program/README.md).
- [Describe one transfer](01-describe-a-design/example-design-with-one-transfer.md) to see what a compiler learns from a design.
- [Choose another notebook](../examples/tutorials/README.md) to capture your own model or run a backend.
