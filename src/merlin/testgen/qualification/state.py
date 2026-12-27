"""Generate interleaved setting/use streams from declared banked transfer operands."""

from random import Random

from merlin.contracts.isa.encoding import decode_payload
from merlin.contracts.isa.issue import Data, issues, registers
from merlin.contracts.isa.operands import is_setting, references, satisfy


def _encode(instructions, command):
    words = registers(instructions, command)
    return {"instruction": command.instruction,
            "registers": {reg: sum(value << offset for value, offset, _ in fields)
                          for reg, fields in words.items()}}


def replay(isa, stream):
    """Track last-writer provenance from decoded payloads. Never guess initial settings."""
    modes = {row["id"]: row for row in isa["instructions"]}
    state, reads = {}, []
    for index, event in enumerate(stream):
        mode = modes[event["instruction"]]
        name, fields = decode_payload(mode, event["registers"])
        form = next(f for f in mode["payloads"] if f["name"] == name)
        values = {key: value for args in fields.values() for key, value in args.items()}
        if is_setting(form):
            if not any(satisfy(c, {(): values.copy()}) for c in form["cases"] if c["op"] == "config"):
                raise ValueError(f"{index}: setting outside its declared domain")
            bank = (values[form["bank"]],) if form.get("bank") else ()
            state[(name, *bank)] = (index, values)
            continue
        matches = []
        for case in form.get("cases", ()):
            if case["op"] != "move":
                continue
            refs = {tuple(r[1:-1]) for r in references(case) if r[0] == "last"}
            if not refs.issubset(state):
                continue
            context = {(): values.copy(), **{ref: state[ref][1].copy() for ref in refs}}
            if satisfy(case, context):
                matches.append((case, refs))
        if len(matches) != 1:
            raise ValueError(f"{index}: missing setting or ambiguous transfer")
        case, refs = matches[0]
        stride = case["reads"][0]["stride"]
        if not isinstance(stride, list) or stride[0] != "last":
            raise ValueError("no persistent source stride")
        reads.append({"step": index, "writers": sorted(state[ref][0] for ref in refs),
                      "stride": state[tuple(stride[1:-1])][1][stride[-1]]})
    return reads


def _streams(design, memory, width, rng, count):
    instructions = design.isa["instructions"]
    variants = {}
    for stride in (width, 2 * width):
        moves = issues(instructions, "move", [Data("host", 4096, 2, width, stride=stride)],
                       Data(memory, 0, 2, width, block_stride=width))
        for move in moves:
            if len(move.settings) != 1 or len(move.commands) != 1:
                continue
            setting, command = move.settings[0], move.commands[0]
            variants.setdefault((command.instruction, command.form), {})[stride] = (
                _encode(instructions, setting), _encode(instructions, command))
    choices = [v for v in variants.values() if len(v) == 2]
    if not choices:
        raise ValueError("no setting-controlled load with two encodable source strides")
    stream, expected = [], []
    active = {}

    def update(i, stride):
        active[i] = (len(stream), stride)
        stream.append(choices[i][stride][0])

    def consume(i):
        writer, stride = active[i]
        expected.append({"step": len(stream), "writers": [writer], "stride": stride})
        stream.append(choices[i][stride][1])

    # Set distinct streams, revisit old banks, overwrite each one and consume again.
    for i in range(len(choices)):
        update(i, width * (1 + i % 2))
    for i in range(len(choices)):
        consume(i)
        update(i, 3 * width - active[i][1])
        consume(i)
    for _ in range(count):
        i = rng.randrange(len(choices))
        if rng.getrandbits(1):
            update(i, rng.choice(list(choices[i])))
        consume(i)
    observed = replay(design.isa, stream)
    if expected != observed:
        raise AssertionError(f"{memory}: encoded settings do not reproduce requested load strides")
    return {"stream": stream, "reads": observed}


def generate(design, *, seed, count=32):
    """Check encoding and state transitions only. Addresses are synthetic, never dereferenced."""
    if count < 0:
        raise ValueError("expected a nonnegative draw count")
    results, refused = {}, {}
    for memory, props in design.software["memories"].items():
        if "row_elements" not in props:
            refused[memory] = "no declared row width"
            continue
        try:
            results[memory] = _streams(design, memory, props["row_elements"], Random(seed), count)
        except ValueError as error:
            refused[memory] = str(error)
    return {"scope": "decoded_load_settings", "design_sha256": design.sha256, "seed": seed,
            "random_reads": count, "memories": results, "refused": refused}
