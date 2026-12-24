"""Check executed RoCC tile commands against specialized interface dispatches."""

import struct
from collections import Counter, defaultdict
from math import prod

import numpy as np

from merlin.contracts.isa.access import LocalTiles, StridedBytes
from merlin.contracts.isa.encoding import decode, decode_payload
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.numerics.readout import SCALED
from merlin.runtime.abi import Param


def _field(fields, binding):
    _, _, register, name, *_ = binding
    return fields[register][name]


def _binding(design, mapping, readout):
    for name, binding in design.software["readout_bindings"][mapping].items():
        steps = design.numerics["readouts"][name]["steps"]
        if steps == (SCALED if readout["scale"] is not None else []):
            return binding
    raise ValueError("the requested readout has no ISA binding")


def _window_coverage(geometry, shape):
    """Mark source elements that contribute to at least one output window."""
    from merlin.compiler.semantic.convolution import Window2D

    window = Window2D(**{key: tuple(value) for key, value in geometry.items()})
    if tuple(shape) != window.input_shape:
        raise ValueError("direct-window evidence requires the image call buffer in NHWC order")
    _, height, width, _ = shape
    axes = []
    for size, outputs, kernel, stride, dilation, pad in zip(
        (height, width), window.output_spatial, window.kernel, window.stride, window.dilation, window.padding[:2],
        strict=True,
    ):
        coordinates = {out * stride + tap * dilation - pad for out in range(outputs) for tap in range(kernel)}
        axes.append(np.isin(np.arange(size), list(coordinates)))
    y, x = axes
    return np.broadcast_to(y[None, :, None, None] & x[None, None, :, None], shape).ravel()


def _row_source(port, address, pitch, offset, width, buffers, ranges):
    """Recover the row of a dense, original ABI operand from an observed transfer."""
    parameter = buffers[port]
    row_bytes = parameter.nbytes // parameter.shape[0]
    position = address - ranges[port][0] + offset * pitch
    row, column = divmod(position, row_bytes)
    if column + width > row_bytes:
        raise ValueError("a raw projection transfer crosses its original tensor row")
    return port, row


def verify(design, protocol, row, contract, arguments, events):
    """Check all transfers, readout modes, compute and completion within one call."""
    if contract.keys() & {"elementwise", "moves"}:
        raise ValueError("elementwise or move device execution requires a qualified storage and completion verifier")
    inputs, outputs = row["inputs"], row["outputs"]
    buffers = [Param("", port["element"], tuple(port["shape"])) for port in (*inputs, *outputs)]
    ranges = [(address, address + port.nbytes) for address, port in zip(arguments, buffers, strict=True)]
    if any(lo <= 0 or hi <= lo for lo, hi in ranges):
        raise ValueError("specialized dispatch has a null or empty ABI buffer")
    # Native dispatch outputs are fresh. Reads can share storage, except for
    # recurrences whose carried input and staging allocation must be disjoint.
    first_checked = 1 if "owned_carry" in contract else len(inputs)
    for index in range(first_checked, len(ranges)):
        start, end = ranges[index]
        if any(start < other_end and other_start < end for other_start, other_end in ranges[:index]):
            if "owned_carry" in contract:
                raise ValueError("recurrence requires disjoint input and output staging buffers")
            raise ValueError("specialized dispatch output overlaps another ABI buffer")
    result_coverage = [np.zeros(port.nbytes, dtype=bool) for port in buffers[len(inputs):]]
    geometry = contract["window"]
    image_used = np.zeros(buffers[0].nbytes, dtype=bool) if geometry else None
    readouts = contract["readouts"]
    if len(readouts) != len(outputs):
        raise ValueError("command checking requires one readout per output")
    bindings = [_binding(design, contract["mapping"], readout) for readout in readouts]
    mapping = design.software["mappings"][contract["mapping"]]
    operand, result = (design.memory(mapping[key]) for key in ("operand_storage", "result_storage"))
    operand_bits, result_bits = (design.numerics["formats"][space["format"]]["bits"] for space in (operand, result))
    if operand_bits % 8 or result_bits % 8:
        raise ValueError("command evidence requires byte-aligned local elements")
    modes = {row["id"]: row for row in design.isa["instructions"]}
    disallowed = forbidden(design)
    load_config = {}
    store_config = None
    counts = Counter()
    retained = contract["retained_port"]
    result_lhs = contract.get("result_lhs_ports")
    lhs_ports = set(result_lhs or ())
    input_rows, accumulator_rows = {}, {}
    # Each load creates a new generation of the local weight rows. A generation
    # is reused if it serves two distinct accumulator lifetimes.
    weights = {}
    image_rows = {}
    uses = defaultdict(set)
    stored_results = defaultdict(set)
    active_weights = set()
    accumulator = {}
    preload = None
    execute_config = None
    accumulator_stride = None
    pending = False
    for pc, word, rs1, rs2 in events:
        if word is None:
            counts["fences"] += 1
            pending = False
            continue
        name, word_fields = decode(modes.values(), word)
        if name in disallowed or not (word_fields.get("xs1") and word_fields.get("xs2")):
            raise ValueError(f"illegal instruction {name} at 0x{pc:x}")
        payload, fields = decode_payload(modes[name], {"rs1": rs1, "rs2": rs2})
        pending = True
        if payload == "load":
            key = (protocol.config_types[1], fields["rs1"]["state"])
            load_config[key] = (fields["rs2"]["host_stride_bytes"], fields["rs1"]["shrink"])
        elif payload == "store":
            if fields["rs1"]["pool_stride"]:
                raise ValueError("pooled store does not implement the declared readout")
            store_config = (name, payload, fields)
        elif payload == "move_in":
            counts["loads"] += 1
            required = protocol.uses.get(name, ())
            if len(required) != 1:
                raise ValueError(f"missing load context for {name}")
            config, _, state = required[0].rpartition("#")
            if not state.isdecimal() or (config, int(state)) not in load_config:
                raise ValueError(f"{name} has no active load configuration")
            pitch, shrink = load_config[config, int(state)]
            move = fields["rs2"]
            address = fields["rs1"]["host_address"]
            to_accumulator = move["destination_is_accumulator"]
            size = (result_bits if to_accumulator and not shrink else operand_bits) // 8
            width, rows = move["destination_columns"] * size, move["destination_rows"]
            local, ports = move["destination_row"], []
            if min(width, rows) < 1 or move["destination_garbage"]:
                raise ValueError(f"{name} has an empty or invalid move-in tile at 0x{pc:x}")
            storage = result if to_accumulator else operand
            try:
                LocalTiles(local, rows, move["destination_columns"], storage["rows"], storage["row_elements"])
            except ValueError as error:
                raise ValueError(f"{name} move-in tile exceeds a local storage row or depth at 0x{pc:x}") from error
            if address:
                footprint = StridedBytes(address, rows, pitch, width)
                ports = [i for i, (lo, hi) in enumerate(ranges[:len(inputs)]) if footprint.within(lo, hi)]
                if not ports:
                    raise ValueError(f"{name} reads outside the admitted input buffers at 0x{pc:x}")
                if retained in ports:
                    counts["retained_loads"] += 1
            if to_accumulator:
                for i in range(local, local + rows):
                    accumulator.pop(i, None)
                    accumulator_rows.pop(i, None)
            else:
                source = next((port for port in ports if port in lhs_ports), None)
                for i in range(local, local + rows):
                    weights[i] = counts["loads"] if retained in ports else None
                    if lhs_ports:
                        if source is None:
                            input_rows.pop(i, None)
                        else:
                            input_rows[i] = _row_source(source, address, pitch, i - local, width, buffers, ranges)
                    if image_used is not None:
                        if 0 in ports:
                            image_rows[i] = (address - ranges[0][0] + (i - local) * pitch, width)
                        else:
                            image_rows.pop(i, None)
        elif payload == "preload":
            preload = fields
        elif payload in ("compute", "compute_accumulate"):
            if preload is None or execute_config is None:
                raise ValueError(f"{name} has no pending preload or execute configuration")
            counts["computes"] += 1
            destination = preload["rs2"]
            if image_used is not None:
                activation = fields["rs1"]
                if activation["a_garbage"] or activation["a_is_accumulator"]:
                    raise ValueError(f"{name} does not consume a scratchpad image tile at 0x{pc:x}")
                start, height, stride = activation["a_row"], activation["a_rows"], execute_config["a_stride"]
                if (execute_config["transpose_a"] or min(height, stride, activation["a_columns"]) < 1
                        or activation["a_columns"] > operand["row_elements"]
                        or start + (height - 1) * stride >= operand["rows"]):
                    raise ValueError(f"{name} has an invalid or unsupported image row walk at 0x{pc:x}")
                for local in range(start, start + height * stride, stride):
                    if (source := image_rows.get(local)) is not None:
                        offset, nbytes = source
                        used = min(nbytes, activation["a_columns"] * operand_bits // 8)
                        image_used[offset:offset + used] = True
            if destination["destination_is_accumulator"]:
                local, rows = destination["destination_row"], destination["destination_rows"]
                if min(rows, destination["destination_columns"]) < 1 or local + rows > result["rows"]:
                    raise ValueError(f"{name} compute tile is outside accumulator storage at 0x{pc:x}")
                lifetime = (accumulator.get(local) if destination["destination_accumulate"] else None) or counts["computes"]
                for i in range(local, local + rows):
                    accumulator[i] = lifetime
                if lhs_ports:
                    activation = fields["rs1"]
                    stride = execute_config["a_stride"]
                    if (activation["a_garbage"] or activation["a_is_accumulator"] or execute_config["transpose_a"]
                            or stride < 1 or rows > activation["a_rows"] or accumulator_stride != 1):
                        raise ValueError(f"{name} cannot establish dense projection row provenance at 0x{pc:x}")
                    for offset in range(rows):
                        origin = input_rows.get(activation["a_row"] + offset * stride)
                        accumulator_row = local + offset
                        if (origin is None or destination["destination_accumulate"]
                                and accumulator_rows.get(accumulator_row) != origin):
                            raise ValueError(f"{name} changes or loses the source row of a raw result at 0x{pc:x}")
                        accumulator_rows[accumulator_row] = origin
                operand_tile = preload["rs1"]
                if payload == "compute":
                    active_weights = set()
                if payload == "compute" and not operand_tile["preload_garbage"] and not operand_tile["preload_is_accumulator"]:
                    base, height = operand_tile["preload_row"], operand_tile["preload_rows"]
                    active_weights = {weights.get(i) for i in range(base, base + height)} - {None}
                uses[lifetime].update(active_weights)
            preload = None
        elif payload == "mvout":
            if store_config is None:
                raise ValueError("a device store has no active store configuration")
            move = fields["rs2"]
            address = fields["rs1"]["host_address"]
            pitch = store_config[2]["rs2"]["host_stride_bytes"]
            candidates = [i for i, (lo, hi) in enumerate(ranges[len(inputs):]) if lo <= address < hi]
            if len(candidates) != 1 or not move["source_is_accumulator"]:
                raise ValueError(f"{name} does not store an accumulator to an admitted output at 0x{pc:x}")
            output, = candidates
            binding = bindings[output]
            control = binding["control"]
            if (name, payload) != tuple(control[:2]) or _field(fields, control) != control[-1]:
                raise ValueError(f"{name} uses the wrong accumulator readout width at 0x{pc:x}")
            if gain := binding.get("scale"):
                expected = struct.unpack("<I", struct.pack("<f", readouts[output]["scale"]))[0]
                activation = binding.get("relu_after_narrow")
                if tuple(store_config[:2]) != tuple(gain[:2]) or _field(store_config[2], gain) != expected:
                    raise ValueError(f"{name} uses the wrong readout gain at 0x{pc:x}")
                if activation is not None and _field(store_config[2], activation) != (
                    activation[-1] if readouts[output]["relu"] else 0
                ):
                    raise ValueError(f"{name} uses the wrong readout activation at 0x{pc:x}")
            size = buffers[len(inputs) + output].nbytes // prod(outputs[output]["shape"])
            width, rows = move["source_columns"] * size, move["source_rows"]
            first = move["source_row"]
            if move["source_garbage"] or any(i not in accumulator for i in range(first, first + rows)):
                raise ValueError(f"{name} reads accumulator rows without a computed result at 0x{pc:x}")
            for lifetime in {accumulator[i] for i in range(first, first + rows)}:
                for load in uses[lifetime]:
                    stored_results[load].add(output)
            offset = address - ranges[len(inputs) + output][0]
            covered = result_coverage[output]
            if min(width, rows) < 1:
                raise ValueError(f"{name} stores outside its output buffer at 0x{pc:x}")
            footprint = StridedBytes(offset, rows, pitch, width)
            if not footprint.within(0, len(covered)):
                raise ValueError(f"{name} stores outside its output buffer at 0x{pc:x}")
            for y, (start, end) in enumerate(footprint.intervals()):
                if result_lhs is not None:
                    _, source_row = _row_source(len(inputs) + output, address, pitch, y, width, buffers, ranges)
                    if accumulator_rows.get(first + y) != (result_lhs[output], source_row):
                        raise ValueError(f"{name} writes a raw projection from the wrong accumulator row at 0x{pc:x}")
                covered[start:end] = True
            counts["stores"] += 1
        elif payload == "execute":
            execute_config = fields["rs1"]
            accumulator_stride = fields["rs2"]["c_stride"]
        elif payload == "flush":
            weights.clear()
            image_rows.clear()
            active_weights.clear()
            accumulator.clear()
            accumulator_rows.clear()
            input_rows.clear()
            preload = None
        else:
            raise ValueError(f"no specialized dispatch semantics for {name}/{payload}")
    if not counts["computes"] or pending:
        raise ValueError("specialized device call needs compute and a completion fence")
    if any(not covered.all() for covered in result_coverage):
        raise ValueError("device stores do not cover all live dispatch outputs")
    if image_used is not None and not image_used[_window_coverage(geometry, inputs[0]["shape"])].all():
        raise ValueError("direct convolution did not consume the contributing bytes of the original image")
    if retained is not None:
        counts["reused_weight_loads"] = sum(len(outputs) > 1 for outputs in stored_results.values())
        if not counts["reused_weight_loads"]:
            raise ValueError("no retained weight load served multiple accumulator results")
    return dict(counts)
