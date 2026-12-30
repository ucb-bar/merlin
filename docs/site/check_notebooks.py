"""Validate the catalog and run the CPU tutorials without saving cell outputs."""

import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

DIRECTORY = Path(__file__).resolve().parents[2] / "examples/tutorials"
CPU = ("00-placement.ipynb", "06-transformations-lib.ipynb")
COLAB = "https://colab.research.google.com/github/ucb-bar/merlin/blob/main/examples/tutorials/"


def main():
    index = (DIRECTORY / "README.md").read_text()
    names = {p.name for p in DIRECTORY.glob("*.ipynb")}
    listed = set(re.findall(r"\]\(([^/()]+\.ipynb)\)", index))
    if names != listed:
        raise ValueError(f"Notebook index mismatch: {names ^ listed}")
    launches = set(re.findall(r"\]\((https://colab\.research\.google\.com/[^)]+)\)", index))
    if launches != {COLAB + name for name in CPU}:
        raise ValueError("Colab links must match the tested CPU tutorials")
    for name in sorted(names):
        notebook = nbformat.read(DIRECTORY / name, as_version=4)
        nbformat.validate(notebook)
        if name in CPU:
            NotebookClient(notebook, kernel_name="python3", timeout=120).execute(cwd=str(DIRECTORY))
            print(f"Executed {name} ({len(notebook.cells)} cells)")
    print(f"Validated {len(names)} notebooks")


if __name__ == "__main__":
    main()
