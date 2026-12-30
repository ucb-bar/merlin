"""Development-only ELF reuse for the evaluator's built-in, static harness.

This boundary accepts Merlin-generated harnesses and relocatable objects only.
Provider scripts, user libraries, assembly, maps and sessions take the normal
link path. The adapter supplying the harness owns the embedded capture file.
"""

import json
import os
import subprocess
from pathlib import Path

from merlin.common.digest import sha256_bytes, sha256_file
from merlin.infra import build_receipts


def _dependencies(tools, sources, artifact, libraries):
    from merlin.runtime.toolchain import CFLAGS, DEVICE_LIBRARIES

    if tools.native is not None or artifact.suffix != ".o" or tools.cflags != CFLAGS:
        return None
    if any(os.getenv(k) for k in ("GCC_EXEC_PREFIX", "COMPILER_PATH", "LIBRARY_PATH", "LD_PRELOAD")):
        return None
    if [p.name for p in sources] not in (["harness.c"], ["harness.c", "capture.S"]):
        return None
    with artifact.open("rb") as stream:
        header = stream.read(18)
    if header[:6] != b"\x7fELF\x02\x01" or header[16:18] != b"\x01\x00":
        return None
    if libraries is None:
        libraries = DEVICE_LIBRARIES
    helpers = {Path(__file__).with_name(name) for name in ("rv64_libc.c", "memref_copy.c", "bf16.c", "errno.c")}
    if any(item not in helpers and item not in ("-lm", "-lc", "-lgcc") for item in libraries):
        return None
    startup = tools.runtime()
    if any(item.suffix != ".o" for item in startup):
        return None
    script = tools.tests / "benchmarks/common/test.ld"
    if any(term in script.read_text() for term in ("INCLUDE", "INPUT(", "GROUP(", "SEARCH_DIR")):
        return None
    driver = [tools.cc, *tools.cflags, *tools._includes()]
    env = tools.child_env()

    def gcc(*args):
        return subprocess.run([*driver, *args], capture_output=True, env=env, check=True, timeout=10).stdout

    def resolve(option):
        path = Path(os.fsdecode(gcc(option).strip()))
        if not path.is_absolute():
            raise ValueError("unresolved driver dependency")
        return build_receipts.tool(path)

    binaries = [build_receipts.tool(tools.cc), *(resolve("-print-prog-name=" + name)
                for name in ("cc1", "as", "collect2", "ld"))]
    support = [resolve("-print-file-name=lib" + item[2:] + ".a") if isinstance(item, str)
               else [item.name, sha256_file(item)] for item in libraries]
    # Resolve transitive headers and macros with the same preprocessor as the
    # actual link. Hash .incbin bytes separately. Only its generated address
    # is transient between grading directories.
    texts = [*sources, *(item for item in libraries if isinstance(item, Path))]
    preprocessed = []
    for source in texts:
        data = gcc("-E", "-P", source)
        if source.name == "capture.S":
            payload = source.with_name("capture.bin")
            literal = json.dumps(str(payload.resolve()), ensure_ascii=False).encode()
            if any(literal not in line for line in data.splitlines() if b".incbin" in line):
                return None
            data = data.replace(literal, sha256_file(payload).encode())
        preprocessed.append([source.name, sha256_bytes(data)])
    return {"tools": binaries, "flags": CFLAGS, "script": sha256_file(script), "startup": [sha256_file(p) for p in startup],
                "libraries": support, "harness": preprocessed, "object": [artifact.name, sha256_file(artifact)]}


def link(tools, sources, artifact, elf, libraries):
    """Restore the exact executable or link normally. Never memoize a linker failure."""
    def invoke():
        return tools.link([*sources, artifact], elf, link_inputs=libraries)

    if not build_receipts.enabled():
        return invoke()
    try:
        inputs = _dependencies(tools, sources, artifact, libraries)
    except (OSError, ValueError, subprocess.SubprocessError):
        return invoke()
    if inputs is None:
        return invoke()
    error = ""

    def build():
        nonlocal error
        error = invoke()
        if not error and elf.stat().st_size <= build_receipts.MAX_BYTES:
            return elf.read_bytes()

    data, hit = build_receipts.reuse("link", inputs, build)
    if hit:
        elf.unlink(missing_ok=True)
        elf.write_bytes(data)
        elf.chmod(0o755)
    return error
