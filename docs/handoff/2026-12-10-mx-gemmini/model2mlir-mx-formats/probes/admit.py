"""Admit bundles with Merlin's own API (elements + storage_type), then run its numerical verify."""
import sys, json, traceback
from merlin.compiler.frontend import open_bundle, prepare
ELEMENTS = frozenset({"bf16", "f8E4M3FN", "f8E5M2", "f8E8M0FNU", "f6E3M2FN", "f6E2M3FN", "f4E2M1FN"})
for path in sys.argv[1:]:
    name = path.rstrip("/").split("/")[-1]
    try:
        bundle = open_bundle(path)
    except Exception as e:
        print(f"{name}: open_bundle REFUSES: {str(e)[:300]}"); continue
    def storage_type(binding, bundle=bundle):
        program = bundle.programs[0].record
        rows = program["arguments"] if hasattr(binding, "kind") else program["results"]
        row = rows[binding.index]; return row.get("element") or ("i8" if row["dtype"] == "ui8" else row["dtype"])
    try:
        programs = prepare(bundle, elements=ELEMENTS, storage_type=storage_type)
        errors = [f for p in programs for f in p.findings if f.severity == "E"]
        warns = sorted({f"{f.rule}" for p in programs for f in p.findings if f.severity == "W"})
        print(f"{name}: prepare ADMITS (errors={len(errors)}, warnings={warns})")
    except Exception as e:
        print(f"{name}: prepare REFUSES: {str(e)[:300]}"); continue
    try:
        from merlin.verification.numerical import verify_program
        p = programs[0]
        r = verify_program(bundle.path, p.name, p.received_text, p.prepared_text)
        print(f"   verify ok={r.get('ok')} {json.dumps({k: v for k, v in r.items() if k in ('results','outputs','agreement','checks')}, default=str)[:400]}")
    except Exception as e:
        print(f"   verify FAILS: {type(e).__name__}: {str(e)[:250]}")
