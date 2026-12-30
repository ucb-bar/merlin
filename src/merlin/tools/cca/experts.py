"""Verify pinned expert collections and lift their declared entry points."""

import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

from merlin.infra.artifacts import file_sha256, write_json
from merlin.tools.cca import analysis, api


def fetch_sources(pins, out):
    """Read the pinned release archive without cloning or executing upstream code."""
    repo = pins["repository"].removeprefix("https://github.com/")
    url = f"https://codeload.github.com/{repo}/tar.gz/{pins['revision']}"
    with urllib.request.urlopen(url, timeout=60) as response:
        raw = response.read(32 << 20)
    if hashlib.sha256(raw).hexdigest() != pins["archive_sha256"]:
        raise ValueError("upstream archive digest differs")
    files = {row["source"]: row["source_sha256"] for row in pins["variants"].values()}
    license_name = Path(pins["license_file"]).name
    files[license_name] = pins["license_sha256"]
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        members = {Path(m.name).parts[1:]: m for m in archive if m.isfile()}
        for name, digest in files.items():
            if name != Path(name).name or name in ("", ".", ".."):
                raise ValueError("expected a source basename")
            if name == license_name:
                member, = (m for path, m in members.items() if len(path) == 1 and path[0].startswith("LICENSE"))
            else:
                member = members[(Path(pins["source_directory"]) / name).parts]
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"{name}: expected a regular file in the source archive")
            with stream:
                data = stream.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{name}: digest differs")
            out.mkdir(parents=True, exist_ok=True)
            (out / name).write_bytes(data)
    return write_json(out / "provenance.json", pins)


def read_sources(directory: Path, *, catalog: Path | None = None):
    """Verify the published source subset. A paired lift must cover the same binaries."""
    def read(name):
        if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("expected a source basename")
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{name}: expected a regular source file")
        return path.read_bytes()

    def checked(name, digest):
        data = read(name)
        if not data or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name}: source digest differs")
        return name, data.decode("utf-8"), digest

    pins = json.loads(read("provenance.json"))
    if not isinstance(pins, dict) or pins.get("schema") != "merlin.cca_collection.v1":
        raise ValueError("expected a pinned expert collection")
    variants = pins.get("variants")
    if not isinstance(variants, dict) or not variants or not isinstance(pins.get("license_file"), str):
        raise ValueError("expected source variants and a license")
    license_file = checked(Path(pins["license_file"]).name, pins.get("license_sha256"))
    files = {}
    for name, row in variants.items():
        if not name.strip() or name.startswith("-") or not isinstance(row, dict):
            raise ValueError("invalid source variant")
        files[name] = checked(row.get("source"), row.get("source_sha256"))
    if catalog is not None:
        programs = api.expert_programs(catalog)
        if programs != {name: row.get("elf_sha256") for name, row in variants.items()}:
            raise ValueError("expert IDs or binaries differ between sources and CCA")
    return files, license_file


def _file(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError(f"invalid collection path {name!r}")
    return path


def prepare(design, pins, bundle, facts, out, variants, *, verify_only=False, locations=None):
    """Verify every selected input before generating any program evidence."""
    source = out / "sources"
    bundle = _file(bundle, pins["bundle"]) if pins["bundle"] != "." else bundle.resolve()
    locations = locations or {}

    def local(name):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"invalid collection path {name!r}")
        return _file(bundle, locations.get(name, name))

    variants = variants or list(pins["variants"])
    files = dict(pins.get("artifacts", {}))
    if verify_only:
        files.update(pins.get("inventory", {}))
    sources, inputs = {}, {}
    if "license_file" in pins:
        sources[pins["license_file"]] = pins["license_sha256"]
    for variant in variants:
        if not variant.isidentifier() or variant not in pins["variants"]:
            raise ValueError(f"unknown variant {variant!r}")
        row = pins["variants"][variant]
        if "source" in row:
            sources[str(Path(pins["sources"]) / row["source"])] = row["source_sha256"]
        name = str(Path(pins.get("binaries", ".")) / row["elf"])
        inputs[variant] = local(name)
        if name in files and files[name] != row["elf_sha256"]:
            raise ValueError(f"{name}: conflicting binary pins")
        files[name] = row["elf_sha256"]
    for name, digest in (files | sources).items():
        if file_sha256(local(name)) != digest:
            raise ValueError(f"{name}: bundle digest differs")
    if verify_only:
        return write_json(out / "verified.json", {"files": files | sources, "variants": variants})
    source.mkdir(parents=True, exist_ok=True)
    for name in sources:
        (source / Path(name).name).write_bytes(local(name).read_bytes())
    write_json(source / "provenance.json", pins)
    receipts, catalog = {}, {}
    for variant in variants:
        row = pins["variants"][variant]
        elf = inputs[variant]
        entry = row.get("entry")
        if "entry_address" in row:
            if entry is not None:
                raise ValueError(f"{variant}: choose one entry symbol or address")
            entry = int(row["entry_address"], 0)
            from merlin.tools.cca.lifting import load_elf

            if entry not in load_elf(elf).symbols.values():
                raise ValueError(f"{variant}: entry address does not match a symbol in the pinned ELF")
        directory = out / "lifts" / variant
        lift = api.lift(elf=elf, target=design / "spec", facts=facts, out=directory, entry=entry,
                        registers=row["registers"], buffers={k: (name, size, None)
                                                              for k, (name, size) in row["buffers"].items()},
                        max_events=300_000, budget=2_000_000, html=False)
        status = lift["status"]
        evidence = analysis.analyze(lift)
        del lift
        analysis_path = write_json(directory / "analysis.json", {"schema": "merlin.cca_analysis", "candidate": evidence})
        receipts[variant] = {
            "entry": row.get("entry_address", entry), "scope": row["scope"], "elf_sha256": row["elf_sha256"],
            "lift": (directory / "lifted.json").relative_to(out).as_posix(),
            "analysis": (directory / "analysis.json").relative_to(out).as_posix(),
            "complete": evidence["path"]["complete"], "scalar_steps": status["steps"], "commands": status["commands"],
            "unresolved_effects": len(evidence["barriers"]), "observations": len(evidence["observations"]),
            "scope_of_evidence": "static scalar lift with declared ABI inputs",
        }
        if not receipts[variant]["complete"] or evidence["barriers"]:
            continue
        catalog[variant] = {"analysis": analysis_path.relative_to(out).as_posix(),
                            "analysis_sha256": file_sha256(analysis_path), "program_sha256": row["elf_sha256"],
                            "scope": row["scope"], **({"contract": row["contract"]} if "contract" in row else {})}
    write_json(out / "experts.json", {"schema": "merlin.cca_expert_catalog", "experts": catalog})
    return write_json(out / "index.json", {"sources": "sources/provenance.json", "kernels": receipts})


def export_sources(collection, checkout, out):
    """Inventory one immutable Git tree. Never run a build step supplied by a collection."""
    import subprocess

    pins = json.loads(collection.read_text())
    revision = pins["revision"]
    if (pins.get("schema") != "merlin.cca_sources.v1" or len(revision) != 40
            or any(c not in "0123456789abcdef" for c in revision)):
        raise ValueError("expected an exact source revision")
    directory = Path(pins["source_directory"])
    recursive = pins.get("recursive", False)
    if type(recursive) is not bool or ("pattern" in pins) == ("patterns" in pins):
        raise ValueError("declare one pattern or a list of patterns and an optional recursive flag")
    patterns = pins.get("patterns", [pins.get("pattern")])
    if (directory.is_absolute() or ".." in directory.parts or not directory.parts
            or not isinstance(patterns, list) or not patterns
            or any(not isinstance(p, str) or not p or p.startswith(".") or Path(p).name != p for p in patterns)):
        raise ValueError("expected a repository-relative directory and a local file pattern")

    def git(*args):
        return subprocess.check_output(["git", "-C", checkout, *args])

    listing = git("ls-tree", "-rz" if recursive else "-z", revision + ":" + directory.as_posix()).split(b"\0")
    records = {}
    for entry in filter(None, listing):
        meta, name = entry.decode().split("\t", 1)
        if not any(Path(name).match(pattern) for pattern in patterns):
            continue
        mode, kind, oid = meta.split()
        if (mode not in ("100644", "100755") or kind != "blob" or ".." in Path(name).parts
                or (not recursive and not Path(name).stem.isidentifier())):
            raise ValueError(f"expected a named regular kernel: {name}")
        records[name] = oid
    if not records:
        raise ValueError("no kernels match the declared source pattern")
    notices = {}
    for key in ("license", "notice"):
        if key == "notice" and not any(k in pins for k in ("notice_file", "notice_sha256")):
            continue
        name = pins.get(key + "_file")
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"expected a repository-relative {key} path")
        data = git("show", revision + ":" + name)
        if hashlib.sha256(data).hexdigest() != pins.get(key + "_sha256"):
            raise ValueError(f"the pinned {key} differs")
        notices[key.upper()] = data
    files = {}
    out.mkdir(parents=True, exist_ok=True)
    for name, oid in sorted(records.items()):
        path = _file(out, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = git("cat-file", "blob", oid)
        with path.open("xb") as stream:
            stream.write(data)
        files[name] = hashlib.sha256(data).hexdigest()
    for name, data in notices.items():
        with (out / name).open("xb") as stream:
            stream.write(data)
    return write_json(out / "provenance.json", {"collection": pins, "files": files})


def register(commands):
    parser = commands.add_parser("experts", help="verify a collection of pinned kernels or lift selected entries")
    parser.add_argument("collection", type=Path, help="a design's kernels/<collection>.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkout", type=Path, help="export pinned source files from an existing Git repository")
    source.add_argument("--bundle", type=Path, help="local root containing the collection")
    source.add_argument("--locations", type=Path, help="JSON with a bundle path relative to this file")
    source.add_argument("--fetch-sources", action="store_true", help="verify public archive sources only")
    parser.add_argument("--verify-only", action="store_true", help="verify local files including inventory")
    parser.add_argument("--facts", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variant", action="append")
    parser.set_defaults(func=run)


def run(args):
    pins = json.loads(args.collection.read_text())
    if args.checkout:
        if args.variant or args.verify_only or args.facts:
            raise ValueError("--checkout exports source files only")
        print(export_sources(args.collection, args.checkout, args.out))
        return 0
    if pins.get("schema") != "merlin.cca_collection.v1":
        raise ValueError("expected merlin.cca_collection.v1")
    if args.fetch_sources:
        if not pins.get("repository") or args.verify_only or args.variant:
            raise ValueError("--fetch-sources needs a public collection and fetches all its sources")
        print(fetch_sources(pins, args.out))
        return 0
    bundle = args.bundle
    locations = {}
    if args.locations:
        local = json.loads(args.locations.read_text())
        bundle = args.locations.parent / local["bundle"]
        locations = local.get("files", {})
        if not isinstance(locations, dict) or not all(isinstance(v, str) for v in locations.values()):
            raise ValueError("locations.files must map collection paths to local paths")
    if not args.facts and not args.verify_only:
        raise ValueError("lifting requires --facts")
    print(prepare(args.collection.resolve().parents[1], pins, bundle, args.facts, args.out,
                  args.variant, verify_only=args.verify_only, locations=locations))
    return 0
