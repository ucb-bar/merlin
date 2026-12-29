"""Match a rolling row, tile, readout and fence binding to the executed RoCC commands."""

from collections import Counter
from itertools import zip_longest
from math import prod

from xdsl.dialects.builtin import TensorType

from merlin.contracts.isa.encoding import decode, decode_payload, encode_payload
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.numerics.readout import SCALED, scale_bits


def _tile(prefix, row, columns, rows, **flags):
    return {f"{prefix}_{key}": value for key, value in dict(row=row, columns=columns, rows=rows, **flags).items()}


def _binding_field(ref, fields):
    _, _, register, name, value = ref
    fields[register][name] = value


def _tiles(extent, tile):
    return (extent + tile - 1) // tile


def _readout(design, dispatch, conv):
    """Bind the emitter's ABI to a checked, exact structured window body."""
    # The checked native host graph materializes canonical NHWC and tap-major
    # weights and restores any source result transpose after the device call.
    def elements(values):
        return [str(v.type.element_type) if isinstance(v.type, TensorType) else None for v in values]

    inputs, output = elements(dispatch.call.operands), elements(dispatch.call.results)
    if (inputs, output) == (["i8", "i8"], ["i32"]):
        return "raw"
    if ((inputs, output) == (["i8", "i8", "i32"], ["i8"])
            and dispatch.call.operands[2].type.get_shape() == (conv.filters,)
            and design.numerics["readouts"]["scaled"]["steps"] == SCALED):
        return "scaled"  # the checked window body adds bias and then clamps with gain one
    raise ValueError("rolling trace requires a raw i32 window or a biased i8 window with unit scale")


def _configuration(stride, channels, filters, tile, narrowed, binding, layout):
    identity = scale_bits(1.0)
    stride_field, gain = layout["host_pitch"], layout["gain"]
    yield "flush", {"rs1": {"skip": 0}}
    yield "execute", {"rs1": {"dataflow": 1, layout["input_pitch"]: stride, gain: identity},
                      "rs2": {layout["output_pitch"]: 1}}

    def load(state, stride_bytes):
        return "load", {"rs1": {"state": state, "scale_bits": identity, "block_stride": tile, layout["repeat"]: 1},
                        "rs2": {stride_field: stride_bytes}}

    yield load(0, channels)
    yield load(1, filters)
    stride_bytes = filters * (1 if narrowed else 4)
    fields = {"rs2": {stride_field: stride_bytes}}
    if narrowed:
        _, _, register, name = binding["scale"]
        fields.setdefault(register, {})[name] = identity
    else:
        fields["rs2"][gain] = identity
    yield "store", fields
    if narrowed:
        yield load(2, 0)


def _expected(design, dispatch, conv, plan, receipt, arguments, effects, exit_name):
    """Expand target ABI effects using source shapes and the verified placement only."""
    layout = design.software["programming"]["row_transfer"]
    window = plan.window
    _, _, _, channels = window.input_shape
    filters = conv.filters
    kh, kw = window.kernel
    oh, ow = window.output_spatial
    sh, sw = window.stride
    dh, dw = window.dilation
    _, left, _, _ = window.padding
    narrowed = exit_name == "scaled"
    if ((plan.output_x_first, plan.output_y_first, plan.output_x_count, plan.output_y_count) != (0, 0, ow, oh)
            or plan.image_windows != 1 or plan.cache.start != 0):
        raise ValueError("rolling trace requires the full convolution in one reusable image ring")
    mapping = design.software["mappings"][dispatch.mapping]
    tm, tn, tk = mapping["tile"]
    scratch, sums = (design.memory(mapping[key]) for key in ("operand_storage", "result_storage"))
    if tm != tn or tm != tk or scratch["row_bytes"] != tk or sums["row_bytes"] != 4 * tn:
        raise ValueError("rolling trace requires equal tile dimensions and signed i8/i32 row storage")
    stage = {row["role"]: row for row in mapping["stages"]}
    product = stage["first_product"]
    if product["instruction"] != stage["next_product"]["instruction"]:
        raise ValueError("rolling trace requires one described product command")
    constants = {control["field"]: control["constant"] for control in product["controls"]
                 if control["register"] == "rs2" and "constant" in control}
    # When B is absent, the legacy native emitter uses the entire low
    # address word set to one. Derive its covered fields from the ISA layout,
    # including ignored normalization bits. The declared absent-B controls
    # still need to agree with the physical pattern.
    forms = [form for mode in design.isa["instructions"] if mode["id"] == product["instruction"]
             for form in mode["payloads"] if form["name"] == "compute"]
    if len(forms) != 1:
        raise ValueError("rolling trace requires a declared preloaded compute payload")
    payload, = forms
    unused = layout["unused_operand"]
    absent_b = {field["name"]: (1 << field["width"]) - 1 for register in payload["registers"]
                if register["register"] == "rs2" for field in register["fields"]
                if field["name"].startswith(unused + "_") and field["offset"] + field["width"] <= 32}
    if not constants or not absent_b or constants != {key: absent_b.get(key) for key in constants}:
        raise ValueError("rolling trace B-absent word disagrees with the declared product")

    exits = design.software["readout_bindings"][dispatch.mapping]
    binding = exits[exit_name]
    readout = binding["control"]
    bias_binding = exits["raw"]["bias_preload"] if narrowed else None
    panel = receipt["panel_tiles"]
    planes, pixels = _tiles(channels, tk), (ow - 1) * sw + (kw - 1) * dw + 1
    padded_row, remainder = divmod(plan.row_stride_bytes, tk)
    weights_base = plan.required_bytes // tk
    if (type(panel) is not int or not 1 <= panel <= _tiles(filters, tn)
            or remainder or padded_row < planes * pixels
            or plan.cache.space != mapping["operand_storage"]
            or plan.cache.size > scratch["rows"] // scratch["banks"] * tk
            or weights_base + kh * kw * planes * panel * tk > scratch["rows"]
            or panel * tm > sums["rows"]):
        raise ValueError("rolling trace storage differs from the admitted row and panel domains")
    if len(arguments) != 3 + narrowed:
        raise ValueError("rolling trace has an unexpected native ABI arity")
    image_base, weight_base, *ports = arguments
    (bias_base, out_base) = ports if narrowed else (None, ports[0])

    # IDs for the three mover contexts follow the emitted protocol. Check them
    # against the live ISA load configuration as their transfers are decoded.
    yield from _configuration(sw, channels, filters, tk, narrowed, binding, layout)

    def stage_row(source_byte, cache_byte, valid, **_):
        local = cache_byte // tk
        first, last = (point + left for point in plan.source_columns)
        if not valid:
            first = last = 0
        for channel in range(0, channels, tk):
            depth = min(tk, channels - channel)
            plane = local + channel // tk * pixels
            for start, stop, source in ((0, first, False), (first, last, True), (last, pixels, False)):
                for x in range(start, stop, tm):
                    addr = image_base + source_byte + (x - first) * channels + channel
                    yield "move_in:0", {"rs1": {"host_address": addr if source else 0},
                                        "rs2": _tile("destination", plane + x, depth, min(tm, stop - x))}

    out_bytes = 1 if narrowed else 4
    abi_sizes = (prod(window.input_shape), kh * kw * channels * filters,
                 *((4 * filters,) if narrowed else ()), oh * ow * window.input_shape[0] * filters * out_bytes)
    ranges = [(base, base + size) for base, size in zip(arguments, abi_sizes, strict=True)]
    if any(lo <= 0 or hi > 2**64 for lo, hi in ranges):
        raise ValueError("rolling command replay received an invalid ABI address")
    lo, hi = ranges[-1]
    if any(lo < end and start < hi for start, end in ranges[:-1]):
        raise ValueError("rolling command replay output overlaps an input")

    def reduction():
        return ((tap, channel) for tap in range(kh * kw) for channel in range(0, channels, tk))

    for f in range(0, filters, panel * tn):
        tiles = min(panel, _tiles(filters - f, tn))

        def columns(j):
            return min(tn, filters - f - j * tn)

        def weight_slot(tap, channel, j):
            return weights_base + ((tap * planes + channel // tk) * panel + j) * tk

        for tap, channel in reduction():
            for j in range(tiles):
                address = weight_base + (tap * channels + channel) * filters + f + j * tn
                yield "move_in:1", {"rs1": {"host_address": address},
                                    "rs2": _tile("destination", weight_slot(tap, channel, j), columns(j),
                                                 min(tk, channels - channel))}
        for kind, effect in effects:
            if kind == "stage_row":
                yield from stage_row(**effect)
                continue
            if kind == "await_transport":
                yield "fence", {}
                continue
            if kind == "complete":
                continue  # the last consumer below already issues this fence
            if kind not in ("consume", "consume_group"):
                raise ValueError(f"unsupported rolling SCF effect {kind}")
            y, image = effect["output_y"], effect["image"]
            for output_y in range(y, y + effect.get("output_rows", 1)):
                for x in range(0, ow, tm):
                    rows = min(tm, ow - x)
                    if narrowed:
                        for j in range(tiles):
                            fields = {"rs1": {"host_address": bias_base + 4 * (f + j * tn)},
                                      "rs2": _tile("destination", j * tm, columns(j), rows)}
                            _binding_field(bias_binding, fields)
                            yield "move_in:2", fields
                    for tap, channel in reduction():
                        row = (output_y * sh + tap // kw * dh) % plan.image_slots
                        local_a = row * padded_row + channel // tk * pixels + x * sw + tap % kw * dw
                        depth = min(tk, channels - channel)
                        for j in range(tiles):
                            yield "preload", {
                                "rs1": _tile("preload", weight_slot(tap, channel, j), columns(j), depth),
                                "rs2": _tile("destination", j * tm, columns(j), rows, is_accumulator=1,
                                             accumulate=int(narrowed or bool(tap or channel))),
                            }
                            yield "compute", {"rs1": _tile("a", local_a, depth, rows),
                                              "rs2": {**_tile(unused, 0, tn, tk), **absent_b}}
                    for j in range(tiles):
                        index = ((image * oh + output_y) * ow + x) * filters + f + j * tn
                        fields = {"rs1": {"host_address": out_base + index * out_bytes},
                                  "rs2": _tile("source", j * tm, columns(j), rows, is_accumulator=1)}
                        _binding_field(readout, fields)
                        yield readout[1], fields
                    yield "fence", {}


def load_context(form, stride_field):
    """The host stride of a move-in selects its load configuration bank."""
    banks = set()
    for case in form["cases"]:
        strides = [access.get("stride") for access in case["reads"]
                   if isinstance(access, dict) and access.get("memory") == "host"]
        match strides:
            case [["last", "load", int(bank), field]] if type(bank) is int and field == stride_field:
                banks.add(bank)
            case _:
                raise ValueError("rolling move-in requires one host stride in every case")
    if len(banks) == 1:
        return banks.pop()
    raise ValueError("rolling move-in requires one spec-defined host stride bank")


def compare_rolling_commands(design, dispatch, plan, receipt, arguments, events, effects):
    """Match every executed command's decoded words and fence order to the physical source projection."""
    conv = dispatch.window()
    exit_name = _readout(design, dispatch, conv)
    programming = design.software["programming"]
    if (programming["ingress"], programming["hazard_policy"], programming["retirement"],
            programming["completion"]["engine"]["load"]) != (
            "rocc_ready_valid", "hardware_reservation_station", "reservation_tag_completion", "local rows written",
    ):
        raise ValueError("rolling trace requires synchronous RoCC reservation-station completion")
    mapping = design.software["mappings"][dispatch.mapping]
    stages = {row["role"]: row["instruction"] for row in mapping["stages"]}
    readout = design.software["readout_bindings"][dispatch.mapping][exit_name]["control"]
    layout = programming["row_transfer"]
    configure = design.software["readout_bindings"][dispatch.mapping]["scaled"]["scale"][0]
    opcodes = {"flush": layout["flush"], "execute": configure, "load": configure, "store": configure,
               "preload": stages["load_weights"], "compute": stages["first_product"], readout[1]: readout[0]}
    modes = {mode["id"]: mode for mode in design.isa["instructions"]}
    prohibited = forbidden(design)
    scope = _expected(design, dispatch, conv, plan, receipt, arguments, effects, exit_name)
    counts = Counter()
    config_states = set()
    for index, (expected, event) in enumerate(zip_longest(scope, events)):
        if index >= 1_000_000:
            raise ValueError("rolling command replay exceeded its operation budget")
        if expected is None or event is None:
            raise ValueError(f"rolling command stream length differs at command {index}")
        pc, word, rs1, rs2 = event
        use, wanted = expected
        payload, _, state = use.partition(":")
        observed, actual = "fence", {}
        form = None
        if word is not None:
            name, operands = decode(modes.values(), word)
            if name in prohibited or not operands.get("xs1") or not operands.get("xs2"):
                raise ValueError(f"illegal rolling instruction at 0x{pc:x}")
            observed, actual = decode_payload(modes[name], {"rs1": rs1, "rs2": rs2})
            if payload in opcodes and name != opcodes[payload]:
                raise ValueError(f"rolling command {index} at 0x{pc:x} is {name}, expected {opcodes[payload]}")
            form = next(form for form in modes[name]["payloads"] if form["name"] == observed)
            encoded = encode_payload(modes[name], observed, actual)
            for register, value in encoded.items():
                raw = {"rs1": rs1, "rs2": rs2}[register]
                # The row ABI uses the literal garbage address for absent
                # B. Its low word is checked exactly, including unused bits.
                if observed == "compute" and register == "rs2" and payload == "compute":
                    value |= (1 << 32) - 1
                if value != raw:
                    raise ValueError(f"rolling instruction has wrong register bits at 0x{pc:x}")
            if observed == "load":
                config_states.add(actual["rs1"]["state"])
            if observed == "move_in":
                if (not state or int(state) not in config_states
                        or load_context(form, layout["host_pitch"]) != int(state)):
                    raise ValueError(f"rolling move-in uses the wrong load context at 0x{pc:x}")
        if observed != payload:
            raise ValueError(f"rolling command {index} at 0x{pc:x} is {observed}, expected {payload}")
        # Fields left unspecified by the source projection must be zero. This
        # catches transposes, garbage reads, narrowing changes and pooling.
        selector = form.get("selector") if form else None
        if any(fields.keys() - actual.get(register, {}).keys() for register, fields in wanted.items()):
            raise ValueError(f"rolling command {index} does not declare all required {observed} fields")
        for register, fields in actual.items():
            for field, value in fields.items():
                default = selector["value"] if selector and (register, field) == (selector["register"], selector["field"]) else 0
                wanted_value = wanted.get(register, {}).get(field, default)
                if value != wanted_value:
                    raise ValueError(f"rolling command {index} at 0x{pc:x} {observed}.{field} is {value}, expected {wanted_value}")
        counts[use] += 1
    return {"exact_match": True, "readout": exit_name, "commands": dict(counts)}
