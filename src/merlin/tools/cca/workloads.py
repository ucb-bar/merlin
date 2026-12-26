"""Small, explicit logical interfaces for pinned expert and candidate evidence.

Physical packing is per tensor. A logical index i first selects outer indices
i // tile in 'order', then the within-tile indices i % tile in the same order.
All tiles must divide exactly. A missing map means dense logical order.
"""

from merlin.common.digest import is_sha256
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
             and t["dtype"] in ("i8", "i32", "e4m3", "e8m0", "bf16"), "tensor type, shape or access")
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


def _mx(contract, tensors):
    _require(set(contract) == {"operation", "tensors", "block", "policy_sha256", "seed"}
             and is_sha256(contract["policy_sha256"]) and contract["seed"] == "zero"
             and type(contract["block"]) is int and contract["block"] > 0, "MX numerical policy or block")
    group = contract["block"]
    args = [(t["shape"], t["dtype"], t["access"]) for t in tensors]
    if contract["operation"] == "mx_matmul":
        _require(len(args) == 5 and len(args[0][0]) == len(args[2][0]) == 2, "MX matrix interface")
        m, k = args[0][0]
        _, n = args[2][0]
        expected = [([m, k], "e4m3", "read"), ([m, k // group], "e8m0", "read"),
                    ([k, n], "e4m3", "read"), ([k // group, n], "e8m0", "read"), ([m, n], "bf16", "write")]
    else:
        _require(len(args) == 3 and len(args[0][0]) == 2, "requantizer interface")
        m, k = args[0][0]
        expected = [([m, k], "bf16", "read"), ([m, k], "e4m3", "write"), ([m, k // group], "e8m0", "write")]
    _require(k % group == 0 and args == expected, "MX code and scale dimensions")


def _connected(contract):
    nodes, outputs = contract["nodes"], contract["outputs"]
    _require(set(contract) == {"operation", "nodes", "outputs"} and isinstance(nodes, list) and len(nodes) >= 2
             and isinstance(outputs, list) and outputs and all(isinstance(o, str) for o in outputs)
             and len(set(outputs)) == len(outputs), "connected region")
    types, writers, consumed = {}, {}, set()
    components = []
    for i, node in enumerate(nodes):
        _require(isinstance(node, dict) and node.get("operation") not in ("connected", "native_graph"), "nested node")
        check_contract(node)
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


def check_contract(contract):
    """Validate declarations. Proving the implementation satisfies them is a separate gate."""
    _require(isinstance(contract, dict), "expected an object")
    op = contract.get("operation")
    if op == "native_graph":
        _require(set(contract) == {"operation", "request_sha256"} and is_sha256(contract["request_sha256"]),
                 "native request digest")
        return
    if op == "connected":
        return _connected(contract)
    tensors = contract.get("tensors")
    _require(isinstance(tensors, list) and tensors, "expected tensors")
    for t in tensors:
        _tensor(t)
    _require(len({t["name"] for t in tensors}) == len(tensors), "duplicate tensor names")
    if op in ("mx_matmul", "mx_requantize"):
        return _mx(contract, tensors)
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
