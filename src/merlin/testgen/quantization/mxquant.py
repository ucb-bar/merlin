"""Pin the independent MXQuant implementation for operand and reduction checks.

Adapted from upstream mxquant_source.py (Apache-2.0). See NOTICE for source and revision.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from shutil import copytree, ignore_patterns
import subprocess
import sys
import tarfile
from threading import RLock


_IMPORT_LOCK = RLock()

REVISION = "47f6ba3ee859c1c81a99f2e3125e33a7e7e1ee3b"
# Digest of the extracted mxq/ tree at REVISION, independent of the workload manifest.
PACKAGE_SHA256 = "4d5054d968c8c6b654f85db41079494d5e30f6608cafa5249c50316a7375ba64"
ARCHIVE_SHA256 = "c5d139d1673cf5bef45f668fb11979148425263c1336ab135a8efdb514b7a93d"


def package_digest(package):
    from merlin.common.cache import tree_digest

    return tree_digest(package, ignore=ignore_patterns("__pycache__"))


def copy_package(package, upstream):
    """Preserve the pinned source and license beside a portable workload bundle."""
    from merlin.common.cache import place

    copytree(package, upstream / "mxq", ignore=ignore_patterns("__pycache__"), copy_function=place)


@dataclass(frozen=True)
class MXQuantSource:
    archive: bytes
    prefix: str

    @classmethod
    def read(cls, path):
        """Read a pinned release archive, or export the pinned commit from a local checkout."""
        path = Path(path).resolve(strict=True)
        if path.is_file():
            data = path.read_bytes()
            if sha256(data).hexdigest() != ARCHIVE_SHA256:
                raise ValueError("MXQuant archive differs from the pinned source")
            return cls(data, "mxquant/")
        data = subprocess.check_output(["git", "-C", str(path), "archive", REVISION, "mxq"])
        return cls(data, "")

    def unpack(self, root):
        """Copy only the tracked mxq package into a new package directory."""
        package = Path(root) / "mxq"
        package.mkdir(parents=True)
        with tarfile.open(fileobj=BytesIO(self.archive), mode="r:*") as archive:
            for member in archive:
                name = member.name.removeprefix(self.prefix)
                path = PurePosixPath(name)
                if not path.parts or path.parts[0] != "mxq":
                    continue
                if ".." in path.parts or not (member.isdir() or member.isfile()):
                    raise ValueError(f"unexpected MXQuant archive entry {name}")
                if member.isfile():
                    destination = package.joinpath(*path.parts[1:])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source:
                        destination.write_bytes(source.read())
        if not all((package / name).is_file() for name in ("__init__.py", "matmul/__init__.py")):
            raise ValueError("pinned archive did not supply the MXQuant matmul package")
        verify_package(package)
        return package

    @contextmanager
    def activate(self, root):
        """Keep one checked MXQuant tree in the interpreter during a capture."""
        package = self.unpack(root)
        with _IMPORT_LOCK:
            # A capture can live in a temporary directory. Do not leave lazy
            # submodule imports bound to a tree the caller is about to remove.
            owns_import = "mxq" not in sys.modules
            try:
                _load_reference(package)
                yield package
            finally:
                if owns_import:
                    for name in tuple(sys.modules):
                        if name == "mxq" or name.startswith("mxq."):
                            sys.modules.pop(name, None)


def verify_package(package):
    if not (package / "__init__.py").is_file() or package_digest(package) != PACKAGE_SHA256:
        raise ValueError("MXQuant source differs from the pinned reference")


def load_reference(package):
    with _IMPORT_LOCK:
        _load_reference(package)


def _load_reference(package):
    """Load the fixed numerical oracle without adding bundle directories to sys.path."""
    from importlib.util import module_from_spec, spec_from_file_location

    verify_package(package)
    if loaded := sys.modules.get("mxq"):
        verify_package(Path(loaded.__file__).resolve().parent)
        return
    spec = spec_from_file_location("mxq", package / "__init__.py")
    module = module_from_spec(spec)
    sys.modules["mxq"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules["mxq"]
        raise
