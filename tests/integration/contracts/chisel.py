"""Build small RTL witnesses in a fresh pytest directory from pinned Scala fragments."""

import hashlib
import subprocess
from pathlib import Path


def pinned_sources(root, pin):
    sources = {}
    for path, digest in pin["sha256"].items():
        data = subprocess.check_output(["git", "-C", root, "show", f"{pin['revision']}:{path}"])
        assert hashlib.sha256(data).hexdigest() == digest, path
        name = Path(path).stem
        assert name not in sources, path
        sources[name] = data.decode()
    return sources


def template(path, sources):
    """Expand inclusive, one-based ranges. Unreferenced source stays outside the harness."""
    result = []
    for line in path.read_text().splitlines(keepends=True):
        if not line.startswith("// include "):
            result.append(line)
            continue
        name, *spans = line.removeprefix("// include ").split()
        lines = sources[Path(name).name].splitlines()
        assert spans, line
        for span in spans:
            first, last = map(int, span.split("-"))
            assert 1 <= first <= last <= len(lines), line
            result.extend(s + "\n" for s in lines[first - 1:last])
    return "".join(result)


def build(directory, harness, entry, *modules):
    script = Path(__file__).resolve().with_name("build_probe.sh")
    subprocess.run(["bash", script, harness.resolve(), entry, *modules], cwd=directory, check=True, timeout=240)
