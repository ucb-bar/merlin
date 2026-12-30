"""Describe the tensors of a compared workload: their names, their sizes and the order their elements are packed in.

Physical packing is per tensor. A logical index i first selects outer indices
i // tile in 'order', then the within-tile indices i % tile in the same order.
All tiles must divide exactly. A missing map means dense logical order.
"""

import json
from dataclasses import dataclass

from merlin.common.digest import canonical_sha256, is_sha256, sha256_bytes
from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import binding_document
from merlin.contracts.numerics.declarations import BinaryFloat
from merlin.contracts.numerics.readout import scale_value


def _require(ok, message):
    if not ok:
        raise ValueError(f"invalid workload contract: {message}")


def _dims(value, rank, least=1):
    return (isinstance(value, list) and len(value) == rank
            and all(type(i) is int and i >= least for i in value))


def _tensor(t):
    _require(isinstance(t, dict) and set(t) - {"packing"} == {"name", "shape", "dtype", "access"}, "tensor fields")
    shape = t["shape"]
    _require(isinstance(t["name"], str) and t["name"] and isinstance(shape, list) and len(shape) in (1, 2, 4)
             and _dims(shape, len(shape)) and t["access"] in ("read", "write")
             and isinstance(t["dtype"], str) and t["dtype"], "tensor type, shape or access")
    if "packing" in t:
        p = t["packing"]
        rank = len(shape)
        _require(isinstance(p, dict) and set(p) == {"order", "tile"}
                 and _dims(p["order"], rank, 0) and sorted(p["order"]) == list(range(rank))
                 and _dims(p["tile"], rank) and all(n % b == 0 for n, b in zip(shape, p["tile"])), "packing map")


def _readout(out, policy):
    if policy == "full" and out["dtype"] == "i32":
        return
    if isinstance(policy, dict) and "group_columns" in policy:
        columns, words = policy.get("group_columns"), policy.get("scale_bits")
        _require(out["dtype"] == "i8" and set(policy) == {"group_columns", "scale_bits", "relu"}
                 and type(policy["relu"]) is bool and type(columns) is int and columns > 0
                 and isinstance(words, list) and len(words) == (out["shape"][-1] + columns - 1) // columns,
                 "grouped readout policy")
        for word in words:
            scale_value(word)
        return
    _require(out["dtype"] == "i8" and isinstance(policy, dict) and set(policy) == {"scale_bits", "relu"}
             and type(policy["scale_bits"]) is int and 0 <= policy["scale_bits"] < 1 << 32
             and type(policy["relu"]) is bool, "readout policy")
    scale_value(policy["scale_bits"])


def _window(window, x, w):
    _require(isinstance(window, dict) and set(window) == {"stride", "dilation", "padding"}
             and _dims(window["stride"], 2) and _dims(window["dilation"], 2)
             and _dims(window["padding"], 4, 0), "convolution window")
    n, h, width, c = x
    kh, kw, depth, f = w
    top, left, bottom, right = window["padding"]
    dy, dx = window["dilation"]
    sy, sx = window["stride"]
    _require(depth == c, "convolution reduction channels")
    return [n, (h + top + bottom - 1 - dy * (kh - 1)) // sy + 1,
            (width + left + right - 1 - dx * (kw - 1)) // sx + 1, f]


@dataclass(frozen=True)
class BlockInterface:
    """Logical direct-code ports of the selected reduction, independent of execution evidence."""

    block: int
    seed: str
    code: str
    scale: str
    result: str
    result_bytes: int
    requantize: bool
    policy_sha256: str

    @classmethod
    def selected(cls, design, binding):
        try:
            return cls._select(design, binding)
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError("incomplete block-scaled numerical or command binding") from error

    @classmethod
    def _select(cls, design, binding):
        profile = design.numerics["policy"]
        cfg = design.software["configuration"]
        protocol = binding.get("dataflow", {}).get("protocol", {})
        actions = [row.get("action") for row in protocol.get("commands", {}).values()]
        modes = [row for row in profile.get("projection_formats", ())
                 if row.get("name") == profile.get("selected_projection")]
        _require(len(modes) == 1 and "product" in actions and profile["selected_projection"] == cfg["projection"],
                 "missing or ambiguous block product")
        mode, = modes
        operand = mode["operand"]
        _require(mode.get("payload_kind") == "encoded_float" and mode.get("elements_per_byte") == 1
                 and operand["bits"] == mode["stored_bits_per_element"] == 8
                 and cfg.get("mesh_dim") in mode["decoder_meshes"]
                 and mode["config_code"] == protocol.get("config_code")
                 and operand["name"] == protocol.get("format"), "unsupported direct-code projection")
        formats = design.numerics["formats"]
        matches = []
        for row in design.software["mappings"].values():
            rule = design.numerics["reductions"][row["reduction"]]
            source = formats[rule["operand"]]
            if (row["operation"] == "matmul" and not row["transpose_weights"]
                    and {"bind_scales", "compute"} <= {s["role"] for s in row["stages"]}
                    and source.get("name") == operand["name"] and source["bits"] == operand["bits"]
                    and source.get("kind") == "floating"):
                matches.append((row, rule))
        _require(len(matches) == 1, "expected a unique mapped block reduction")
        row, rule = matches[0]
        output = formats[rule["result"]]
        _require(output["kind"] == "floating" and output["bits"] % 8 == 0
                 and row["result"].get("readout") == {"dtype": output["name"], "bits": output["bits"]},
                 "block readout differs from the reduction")
        result = output["name"].removesuffix(".raw")
        code = protocol.get("encoding")
        source_layout = BinaryFloat.from_record(formats[rule["operand"]])
        _require(source_layout.layout == code, "block encoding disagrees with the operand bit layout")
        scale = profile.get("operand_scale", {})
        codec, block = scale.get("codec"), scale.get("elements")
        _require(type(block) is int and block > 0 and block == profile.get("scale_block") == cfg.get("scale_block")
                 and type(scale["nonfinite_code"]) is int and 0 < scale["nonfinite_code"] < 1 << 8
                 and isinstance(codec, str) and codec and codec == protocol.get("scale_encoding")
                 and isinstance(code, str) and code and result.upper() in protocol.get("outputs", {}).values(),
                 "missing or inconsistent block format, scale or output binding")
        _require(len({code.lower(), codec.lower(), result}) == 3, "ambiguous code, scale and result types")
        seed = profile.get("initial_accumulator", {}).get(row["reduction"])
        _require(seed == "zero", "a five-port reduction requires an explicit zero initial accumulator")
        return cls(block, seed, code.lower(), codec.lower(), result, output["bits"] // 8,
                   "requantize" in actions, canonical_sha256(design.numerics))

    @classmethod
    def load(cls, spec, target):
        """Only the operator supplies a spec path. A report may identify it by digest."""
        design = load_design(spec)
        binding = binding_document(spec)
        _require(design.sha256 == target.get("spec_sha256"), "selected design differs from the evidence")
        # Match the command binding's serialized identity in load_command_binding.
        digest = sha256_bytes(json.dumps(binding, sort_keys=True).encode())
        _require(digest == target.get("binding_sha256"), "selected binding differs from the evidence")
        return cls.selected(design, binding)


def block_scaled(contract):
    """Only the logical block-scaled declarations need a spec and binding."""
    if not isinstance(contract, dict):
        return False
    if contract.get("operation") == "connected":
        nodes = contract.get("nodes")
        return isinstance(nodes, list) and any(isinstance(node, dict) and node.get("operation") in
                                               ("mx_matmul", "mx_requantize") for node in nodes)
    return contract.get("operation") in ("mx_matmul", "mx_requantize")


def _mx(contract, tensors, interface):
    _require(interface is not None, "block-scaled declarations require an explicit --contract-spec")
    _require(set(contract) == {"operation", "tensors", "block", "policy_sha256", "seed"}
             and contract["policy_sha256"] == interface.policy_sha256 and contract["seed"] == interface.seed
             and type(contract["block"]) is int and contract["block"] == interface.block,
             "MX numerical policy, seed or block differs from the selected design")
    group, code, scale, result = interface.block, interface.code, interface.scale, interface.result
    args = [(t["shape"], t["dtype"], t["access"]) for t in tensors]
    if contract["operation"] == "mx_matmul":
        _require(len(args) == 5 and len(args[0][0]) == len(args[2][0]) == 2, "MX matrix interface")
        m, k = args[0][0]
        _, n = args[2][0]
        expected = [([m, k], code, "read"), ([m, k // group], scale, "read"),
                    ([k, n], code, "read"), ([k // group, n], scale, "read"), ([m, n], result, "write")]
    else:
        _require(interface.requantize and len(args) == 3 and len(args[0][0]) == 2, "requantizer interface")
        m, k = args[0][0]
        expected = [([m, k], result, "read"), ([m, k], code, "write"), ([m, k // group], scale, "write")]
    _require(k % group == 0 and args == expected, "MX code and scale dimensions or dtypes")
    return {code: 1, scale: 1, result: interface.result_bytes}


def _connected(contract, interface):
    nodes, outputs = contract["nodes"], contract["outputs"]
    _require(set(contract) == {"operation", "nodes", "outputs"} and isinstance(nodes, list) and len(nodes) >= 2
             and isinstance(outputs, list) and outputs and all(isinstance(o, str) for o in outputs)
             and len(set(outputs)) == len(outputs), "connected region")
    types, writers, consumed = {}, {}, set()
    components = []
    for i, node in enumerate(nodes):
        _require(isinstance(node, dict) and node.get("operation") not in ("connected", "native_graph"), "nested node")
        check_contract(node, interface=interface)
        parents = set()
        for tensor in node["tensors"]:
            name = tensor["name"]
            kind = {k: v for k, v in tensor.items() if k != "access"}
            if tensor["access"] == "write":
                _require(name not in types, "redefinition or read before producer")
                writers[name] = i
            elif name in writers:
                consumed.add(name)
                parents.add(writers[name])
            _require(types.setdefault(name, kind) == kind, "producer and consumer type or packing mismatch")
        group = {i}
        for component in components.copy():
            if parents & component:
                group |= component
                components.remove(component)
        components.append(group)
    _require(len(components) == 1 and set(outputs) <= writers.keys() and writers.keys() - consumed <= set(outputs),
             "unconnected nodes or missing observable outputs")


def check_contract(contract, *, interface=None):
    """Validate declarations. Proving the implementation satisfies them is a separate gate."""
    _require(isinstance(contract, dict), "expected an object")
    op = contract.get("operation")
    if op == "native_graph":
        _require(set(contract) == {"operation", "request_sha256"} and is_sha256(contract["request_sha256"]),
                 "native request digest")
        return
    if op == "connected":
        return _connected(contract, interface)
    tensors = contract.get("tensors")
    _require(isinstance(tensors, list) and tensors, "expected tensors")
    for t in tensors:
        _tensor(t)
    _require(len({t["name"] for t in tensors}) == len(tensors), "duplicate tensor names")
    if block_scaled(contract):
        return _mx(contract, tensors, interface)
    convolution = op == "conv2d"
    required = {"operation", "tensors", "readout"} | ({"seed", "window"} if convolution else set())
    seed = contract.get("seed", "zero")
    _require(op in ("conv2d", "matmul") and required <= contract.keys() <= required | {"seed"}
             and seed in ("zero", "bias", "accumulator") and len(tensors) == 3 + (seed != "zero"),
             "matmul or conv2d fields and initial accumulator")
    x, w, *initial, out = tensors
    _require(all(t["access"] == "read" for t in tensors[:-1]) and out["access"] == "write"
             and x["dtype"] == w["dtype"] == "i8" and len(x["shape"]) == len(w["shape"]) == (4 if convolution else 2),
             "signed i8 input tensors and output")
    if convolution:
        expected = _window(contract["window"], x["shape"], w["shape"])
    else:
        _require(x["shape"][1] == w["shape"][0], "matrix reduction")
        expected = [x["shape"][0], w["shape"][1]]
    _require(out["shape"] == expected, "output dimensions")
    if initial:
        _require(initial[0]["dtype"] == "i32" and initial[0]["shape"] == (
            expected[-1:] if seed == "bias" else expected), "accumulator seed shape and type")
    _readout(out, contract["readout"])
