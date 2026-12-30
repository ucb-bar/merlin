"""Share the thesis's six colors between prose and command examples."""

import re

# Only whole phrases qualify. Inline code must match in full.
TERMS = {
    "move": (
        "transfer between warps",
        "--buffer", "address registers", "buffer arguments", "buffer transfers", "bytes read",
        "bytes transferred", "copy a buffer", "data movement", "data paths", "data transfer",
        "data transfers", "DMA transfer", "DRAM service rates", "host address", "host transfers",
        "load and store", "load instruction", "loads and stores", "memory accesses",
        "memory loads", "memory traffic", "operand transfers", "reads and writes",
        "store command", "store instruction", "transfer", "transfer count",
        "transfer instructions", "transfer requests", "transfer sizes",
    ),
    "resident": (
        "shared store",
        "scratchpad rows",
        "storage and reuse", "accumulator rows", "bank conflicts", "buffer lifetime", "buffer placement",
        "capacity limits", "device storage", "hidden state", "keep a value on the device",
        "keep the weights", "live ranges", "memory fit", "on-chip", "on-chip memory",
        "on-chip storage", "operand retention", "resident weights", "retained scale",
        "reuse the same buffer", "reuse weights", "rows fit in a memory", "scratchpad",
        "storage capacity", "storage layout", "tile dimensions", "tile reuse", "tile shape",
        "tile size", "vector registers", "weight tile",
    ),
    "compute": (
        "computation", "--mapping", "--transformation", "active thread", "compute instruction",
        "computes a tensor", "convolution", "dot product", "elementwise mapping",
        "elementwise operations", "indexed equation", "indexed equations", "lane operations",
        "matched instructions", "matrix multiplication", "matrix product", "matrix products",
        "mixed-format products", "multiply", "multiply-add", "partial sum", "partial sums",
        "pointwise operations", "quantization", "reduction order", "rewrite rules",
        "rounding mode", "saturating sum", "tensor operations", "tensor product", "whole tensor",
    ),
    "order": (
        "global synchronization",
        "host work and scheduling", "--host", "--jobs", "--repeat", ".env", "previous run", "budget", "child processes",
        "command order", "compile.json", "compiler profile", "control flow", "CPU budget",
        "CPU exercises", "CPU runtime", "dependency graph", "device call", "device calls",
        "disk space", "environment variables", "execution order", "first call", "host call",
        "host code", "host CPU", "host program", "host regions", "host work", "in list order",
        "invocation protocol", "issue order", "launch order", "merge queue", "merlin --help",
        "merlin setup", "modeled cycles", "out-of-tree (OOT) repository", "output tree",
        "path overrides", "phases of a bundle", "pipeline.json", "process environment",
        "program order", "run directory", "shared cache", "staged run", "static driver",
        "synchronization", "wait for completion", "warm calls", "write queue",
    ),
    "hardware": (
        "six files",
        "matrix extension",
        "tile stride",
        "scale configuration",
        "hardware details", "--design", "--engine", "--facts", "--target", "accelerator commands", "command port",
        "config.py", "configuration slot", "design declarations", "design files",
        "design specification", "device commands", "device instructions",
        "hardware configuration", "hardware description", "hardware effects", "hardware fact",
        "hardware facts", "hardware unit", "instruction encoding", "instruction encodings",
        "instruction fields", "instruction packets", "instruction set", "instruction words",
        "isa.py", "isa_encoding.py", "loop registers", "memory-mapped registers",
        "outer-product unit", "register engine", "register fields", "register layout",
        "register width", "RTL names", "RTL ports", "RTL simulation", "RTL simulator",
        "RTL tools", "setup command", "spec directory", "spec/", "spec/sys.py", "RTL",
        "timing model", "vector instructions",
    ),
    "check": (
        "checks", "--case", "--check", "--check each", "adaptive grading", "--dry-run", "--effects", "--qualify", "hypothesis",
        "acceptance criteria", "bit for bit", "bit-exact", "bit-identical", "CCA finding",
        "check it against the RTL", "comparison tests", "compiler under test", "correct outputs",
        "correctness", "correctness checks", "equal outputs", "equivalent forms", "exact test",
        "expected result", "expected results", "failed grade", "final grade", "frozen compiler",
        "grade of a round", "grader", "grading tiers", "held-out cases", "held-out evaluation",
        "held-out inputs", "held-out models", "held-out tests", "independent reference",
        "integration tests", "numerical check", "numerical checks", "numerical comparison",
        "numerical replay", "passes every check", "proof", "proof obligations", "public tests",
        "reference implementation", "reference model", "reference result", "reference results",
        "self-check", "test cases", "test families", "test panels", "test programs", "test suite",
        "timing trials", "validation", "verdict", "verification", "verification checks",
        "verified work",
    ),
}
ROLES = {term.lower(): role for role, terms in TERMS.items() for term in terms}
OPTIONS = {role: {word for word in terms if word.startswith("--")} for role, terms in TERMS.items()}
# Match only parsed call names and field names, never string values or comments.
CALLS = {
    "move": {"load", "store", "transfer", "copy_from", "copy_to"},
    "resident": {"Memory", "scratchpad", "allocate", "retain"},
    "compute": {"Compute", "Equation", "Equations", "matmul", "multiply", "reduce_sum"},
    "hardware": {"Engine", "Command", "Instruction", "configuration_record", "bits"},
    "order": {"wait", "barrier", "synchronize"},
    "check": {"verify", "validate", "assert_equal", "check"},
}
FIELDS = {
    "move": {"bytes_per_ns", "dram.read", "dram.write"},
    "resident": {"scratchpad", "capacity_bytes", "banks", "row_bytes"},
    "compute": {"mapping", "transforms"},
    "hardware": {"design", "target", "rtl_fact", "unit"},
    "order": {"max_rounds", "max_wall_s", "round_timeout_s", "stages", "after"},
    "check": {"held_out", "grader", "gate_group", "outputs_bit_exact", "check", "expected"},
}


def band_tokens(code, names, token):
    """Emphasize the first example of each role, up to three per listing."""
    seen = set()

    def band(match):
        value = match[1].strip().strip('"')
        for role, words in names.items():
            if value in words and role not in seen and len(seen) < 3:
                seen.add(role)
                return f'<span class="{token} band-{role}">{match[1]}</span>'
        return match[0]

    return re.sub(rf'<span class="{token}">([^<]+)</span>', band, code)


MLIR = {
    "compute": {"linalg.generic", "math.roundeven", "arith.maximumf"},
    "order": {"func.call", "schedule.host"},
    "check": {"equivalence.class"},
}


# Only author-selected Markdown emphasis receives color. Ordinary bold text
# (including UI instructions) stays bold on both GitHub and Pages.
def style_emphasis(html):
    def highlight(match):
        text = match[1]
        role = ROLES.get(text.removeprefix("<code>").removesuffix("</code>").lower())
        if not role:
            return match[0]
        return f'<mark class="band-{role}">{text}</mark>'

    return re.sub(r"<strong>(<code>[^<]+</code>|[^<]+)</strong>", highlight, html)


MEANINGS = {
    "move": "data movement (blue)",
    "resident": "storage and reuse (sage)",
    "compute": "computation (gold)",
    "order": "host work and scheduling (gray)",
    "hardware": "hardware details (violet)",
    "check": "checks (rose)",
}


def explain_highlights(html):
    """Explain only colors used on this page, immediately after the first example."""
    matches = list(re.finditer(r'<(mark|span) class="[^"]*?band-(\w+)">', html))
    if not matches:
        return html
    first = matches[0]
    # The glossary already explains every color in a table.
    closing = "</p>" if first[1] == "mark" else "</pre></div>"
    end = html.find(closing, first.end())
    if end == -1 or "</td>" in html[first.end():end]:
        return html
    roles = list(dict.fromkeys(MEANINGS[m[2]] for m in matches))
    if len(roles) > 2:
        roles = [", ".join(roles[:-1]) + ",", roles[-1]]
    note = '<p class="highlight-note">Highlights identify ' + " and ".join(roles) + ".</p>"
    end += len(closing)
    return html[:end] + note + html[end:]
