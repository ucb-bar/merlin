"""Read a licensed source excerpt without granting binary analysis."""

from pathlib import Path

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec(
        name="expert_sources",
        summary="Read pinned expert source files and their license.",
        transport=Transport.BROKER,
        module=__name__,
        actions=(
            Action(
                "expert_source",
                "List expert IDs or read a page of a source file by ID. Use license=true for its license.",
                (),
                (
                    Param("collection", "path", "pinned sources", required=True, positional=True),
                    Param("expert_id", "str", "ID from the listing"),
                    Param("offset", "int", "zero-based character offset"),
                    Param("license", "bool", "read the license instead"),
                ),
                requires_bound=("collection",),
                bound_only=("collection",),
                records_evidence=True,
            ),
        ),
    ),
)


def configure(parser):
    parser.add_argument("collection", type=Path)
    parser.add_argument("--expert-id")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--license", action="store_true")
    parser.set_defaults(func=_read)


def _read(args):
    from merlin.tools.cca.experts import read_sources

    files, license_file = read_sources(args.collection)
    if args.license and args.expert_id is not None:
        raise ValueError("choose either an expert ID or the license")
    if not args.license and args.expert_id is None:
        for name, (filename, text, _) in sorted(files.items()):
            print(f"{name}  {filename}  {len(text)} characters")
        return
    if not args.license and args.expert_id not in files:
        raise ValueError("unknown expert ID")
    filename, text, digest = license_file if args.license else files[args.expert_id]
    if not 0 <= args.offset < len(text):
        raise ValueError("offset outside file")
    end = min(len(text), args.offset + 8000)
    args.broker_evidence.update(file=filename, sha256=digest, start=args.offset, end=end)
    print(f"{filename} [{args.offset}, {end}) of {len(text)}")
    # Frame the page so the broker can trim its envelope without losing source whitespace.
    print(text[args.offset:end])
    print(f"[end {end}]")
