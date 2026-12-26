"""Check the NVDLA ISA against its functional model, NVIDIA's C model, and against the generated register file.

    python examples/designs/nvdla/sims/check_isa.py --hw HW_CHECKOUT --build PREFIX [--only NAME ...]


HW_CHECKOUT and PREFIX are the arguments sims/build.sh was run with. First, the instructions have to be exactly the registers of the
hardware, with the same addresses, fields and reset values. Then every operation runs on the C model with random numbers.
``lower`` gives its register writes, so the rows of isa_operations.py are what is tested, and the meaning of their steps gives the
results to compare with. The layers of a case overlap as far as the hardware allows.
"""

import argparse
import concurrent.futures
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from cmod import ATOM, Trace, kernels, pairs
from merlin.contracts import load_design
from merlin.contracts.isa.csr import CsrFile
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.operations import Use, arguments, lower, operations, select
from merlin.contracts.numerics.arrays import convert, decode
from merlin.contracts.numerics.data_format import DataFormat, FloatType
from merlin.testgen.isa.meaning import meaning

SPEC = Path(__file__).resolve().parents[1] / "spec"
BLOCKS = "GLB MCIF CDMA CSC CMAC_A CMAC_B CACC SDP_RDMA SDP PDP_RDMA PDP CDP_RDMA CDP".split()
FREE, FIRST_ADDRESS = 0xA5, 0x80000000
DONE = {"sdp_group": "sdp_done_status", "pdp_group": "pdp_done_status"}


def check_registers(design, hw):
    """Every register of the hardware has its instruction, and every instruction its register."""
    path = Path(hw) / "outdir/nv_small/spec/manual/opendla.py"
    module = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location("opendla", path))
    spec.loader.exec_module(module)
    found = {row["id"]: row for row in design.isa["instructions"]}
    reset = CsrFile(design.isa).reset
    for block in BLOCKS:
        registers = module.registers[f"NVDLA_{block}"]
        for name in registers["register_list"]:
            register, short = registers[name], name.removesuffix("_0")
            fields = {(key.lower(), register[key]["lsb"], register[key]["size"]) for key in register["field_list"]}
            writable = {row for row in fields if register["write_mask"] >> row[1] & 1}
            write, read = (found.pop(f"{block}_{middle}{short}", None) for middle in ("", "READ_"))
            if any(row and (row["match"] & 0xFFFF) << 2 != register["addr"] for row in (write, read)):
                raise ValueError(f"{block}_{short} is at {register['addr']:#x}")
            if writable != {(row["name"], row["offset"] - 16, row["width"]) for row in (write or {"operands": ()})["operands"]}:
                raise ValueError(f"{block}_{short} has the fields {sorted(writable)}")
            if fields - writable and read is None:
                raise ValueError(f"nothing reads {block}_{short}")
            for entry in (write or {}).get("csr_writes", ()):
                for key, low, width in writable:
                    copies = [value for register_, value in reset.items() if register_.partition("[")[0].partition(".")[0] == entry["csr"]
                              and register_.endswith(f".{key}")]
                    if entry["fields"].get(key) and set(copies) != {register["reset_val"] >> low & (1 << width) - 1}:
                        raise ValueError(f"{block}_{short}.{key} has another reset value")
    if found:
        raise ValueError(f"the hardware has no {sorted(found)}")
    return len(design.isa["instructions"])


@dataclass(frozen=True)
class Layer:
    """One use of an operation. ``sizes`` has its indices and its arguments besides addresses, banks and register groups. ``gap`` is the
    number of unused bytes after every line, ``form`` the number of the format row, and ``bound`` limits the operands. With ``cancels``
    the bias also takes away the sums of the first pixel, so that a scale of 1 shows every bit of the rest. A ``ratio`` or ``scale`` that
    is None is drawn. The scales of a layer with one for each kernel are up to 2**``spread`` times smaller than that."""
    operation: str
    sizes: dict
    form: int = 0
    gap: int = 0
    bound: int = 1 << 18
    cancels: bool = False
    scale: float | None = None
    spread: int = 0
    ratio: float | None = None
    banks: tuple = ()
    seed: int = 0


@dataclass
class Placed:
    """A layer in memory. ``images`` has the bytes of its operands and of the memory around them, by address. ``result`` has the address
    of y, its bytes, a 0 for each byte that can be anything, and the tolerance. These are the channels missing in the last atom."""
    use: Use
    images: dict = field(default_factory=dict)
    result: tuple = ()


def cube(values, line, pitch):
    """The bytes of a tensor [lines, columns, channels]. Unused bytes hold ``FREE``, and missing channels 0."""
    rows, columns, channels = values.shape
    groups, width = -(-channels // ATOM), values.dtype.itemsize
    image = np.full((groups, pitch), FREE, np.uint8)
    padded = np.zeros((rows, columns, groups * ATOM), values.dtype)
    padded[:, :, :channels] = values
    lines = padded.reshape(rows, columns, groups, ATOM).transpose(2, 0, 1, 3).copy().view(np.uint8).reshape(groups, rows, -1)
    for row in range(rows):
        image[:, row * line:row * line + columns * ATOM * width] = lines[:, row]
    return image.tobytes()


class Memory:
    """Hands out addresses."""

    def __init__(self):
        self.end = FIRST_ADDRESS

    def place(self, size):
        address, self.end = self.end, self.end + -(-size // 64) * 64 + 64
        return address


def place(design, layer, memory, groups):
    """Draw the operands of a layer, put them into memory, and compute the result."""
    record = operations(design.isa)[layer.operation]
    row, sizes, rng = record["formats"][layer.form], dict(layer.sizes), np.random.default_rng(layer.seed)
    formats = {name: DataFormat.from_record(name, design.numerics["formats"][row[name]]) for name in record["operands"]}
    names = [name for name in record["operands"] if name not in (*record["results"], *record.get("constants", {})) and not isinstance(
        formats[name].element, FloatType)]
    values = {}
    for name in names:
        kind = formats[name].element
        shape = shape_of(record["operands"][name], sizes)
        low, high = max(kind.min, -layer.bound), min(kind.max, layer.bound - 1)
        values[name] = rng.integers(low, high, shape, endpoint=True).astype(f"int{kind.bits}")
    if "low" in values:
        values["low"], values["high"] = np.sort([values["low"] // 256, values["high"] // 256])
    given = {**sizes}
    numbers, inside = {name: value.astype(float) for name, value in values.items()}, dict(sizes)

    def number(name, value):
        """Use this number for an operand, or the nearest one that its format has."""
        given[name] = formats[name].element.encode(value)
        numbers[name] = formats[name].element.decode(given[name])

    if "ratio" in record["operands"]:
        number("ratio", float(rng.choice([-1, 1]) * 2 ** rng.uniform(-12, 14)) if layer.ratio is None else layer.ratio)
    if "pad_top" in sizes and "kernel" in record["operands"][record["results"][0]]:
        after = [32 * max(sizes["stride_rows"], sizes["stride_columns"])] * 2
        numbers["x"] = np.pad(numbers["x"], ((sizes["pad_top"], after[0]), (sizes["pad_left"], after[1]), (0, 0)))
        inside |= {"pad_top": 0, "pad_left": 0}
    if layer.cancels:
        sums = meaning(record, {**numbers, "bias": 0 * numbers["bias"], "scale": 1.0}, inside)["y"]
        values["bias"] -= sums.reshape(-1, len(values["bias"]))[0].astype(np.int32)
        numbers["bias"] = values["bias"].astype(float)
    if "scale" in record["operands"]:
        shape, element = shape_of(record["operands"]["scale"], sizes), formats["scale"].element
        exact = np.abs(meaning(record, {**numbers, "scale": np.ones(shape)}, inside)["y"])
        if shape:
            largest = np.maximum(exact.reshape(-1, *shape).max(0), 1)
            smaller = 2.0 ** rng.integers(0, layer.spread, shape, endpoint=True)
            numbers["scale"] = np.float32(np.minimum(layer.scale or 100 / largest, element.max) / smaller)
        else:
            number("scale", layer.scale or 100 / max(exact.max(), 1))
    exact = meaning(record, numbers, inside)["y"]
    codes = convert(formats["y"], exact, record["operands"]["y"], None, design.numerics["conversions"]["int8"])["elements"]
    expected = decode(codes, formats["y"].element).astype(np.int8)

    placed = Placed(None)
    for name, value in {**values, "y": expected}.items():
        index = record["operands"][name]
        if not index:
            given[name] = int(value)
            continue
        if name == "bias" and record["operands"]["scale"]:
            for part, pair in zip(("bias", "scale"), pairs(value, numbers["scale"])):
                image = pair.tobytes().ljust(-(-value.size // ATOM) * ATOM * 4, b"\0")
                given[part] = memory.place(len(image))
                placed.images[given[part]] = image
            continue
        if name == "bias":
            low, size = value.astype(np.int16), -(-value.size // ATOM) * ATOM * 2
            image, high = (half.astype(np.int16).tobytes().ljust(size, b"\0") for half in (low, (value - low) >> 16))
            given["bias_high"] = memory.place(len(high))
            placed.images[given["bias_high"]] = high
        elif name == "w" or (name == "b" and "k" in index):
            image = kernels(value if value.ndim == 4 else value[None, None])
        elif len(index) == 1:
            image = value.tobytes().ljust(-(-value.size // ATOM) * ATOM * value.itemsize, b"\0")
        else:
            whole = value if value.ndim == 3 else value[None]
            gap = layer.gap * (value.ndim == 3 and whole.shape[:2] != (1, 1))
            line = whole.shape[1] * ATOM * value.itemsize + gap
            pitch = line * whole.shape[0] + 2 * gap
            image, given[f"{name}.pitch"], given[f"{name}_line"] = cube(whole, line, pitch), pitch, line
        given[name] = memory.place(len(image))
        placed.images[given[name]] = image if name != "y" else bytes([FREE]) * len(image)
        if name == "y":
            placed.result = given[name], image, cube(np.ones_like(whole), line, pitch)
    given |= {name: groups.get(name, 0) for name in ("conv_group", "sdp_group", "sdp_rdma_group", "pdp_group")}
    known = {**record.get("arguments", {})}
    if "data_banks" in known:
        rows, columns, channels = (sizes["x_rows"], sizes["x_columns"], sizes["channel"]) if "channel" in sizes else (1, sizes["m"], sizes["k"])
        weights = len(placed.images[given["w" if "w" in given else "b"]])
        given["data_banks"], given["weight_banks"] = layer.banks or (
            -(-columns * -(-channels // ATOM) * rows // 512), min(-(-weights // 4096), 16))
    wanted = arguments(record, row)
    placed.use = Use(layer.operation, {name: row[name] for name in record["operands"]}, {key: value for key, value in given.items() if key in wanted})
    tolerance = design.numerics["tolerances"][record["tolerance"]]["absolute"] if "tolerance" in record else 0
    placed.result = *placed.result, tolerance
    return placed


def shape_of(index, sizes):
    """The shape of an operand. An index that is an expression belongs to the image of a convolution."""
    return [sizes[part] if part.isidentifier() else sizes["x_rows" if part.startswith("row") else "x_columns"] for part in index]


def build_trace(design, layers, directory):
    """Each layer is configured as soon as its register groups are idle, while the one before it runs. Returns the trace and the results
    to compare: {file: (bytes, 0 for each byte that can be anything, tolerance)}"""
    trace, memory, live, modes = Trace(), Memory(), None, {mode["id"]: mode for mode in design.isa["instructions"]}

    def access(name, **fields):
        blank = {row["name"]: 0 for row in modes[name]["operands"]}
        trace.request(encode(design.isa["instructions"], name, blank | fields))

    access("CDMA_READ_S_CBUF_FLUSH_STATUS", flush_done=1)
    groups, busy, results = {}, {}, {}

    def finish(bit):
        access("GLB_READ_S_INTR_STATUS", **{bit: 1})
        access("GLB_S_INTR_STATUS", **{bit: 1})
        for key in [key for key, waited in busy.items() if waited == bit]:
            del busy[key]

    for number, layer in enumerate(layers):
        placed = place(design, layer, memory, groups)
        for address, image in placed.images.items():
            trace.load(address, image)
        used = {name: value for name, value in placed.use.arguments.items() if name.endswith("_group")}
        for key in used.items():
            if key in busy:
                finish(busy[key])
        commands, live = lower(design, [placed.use], live)
        for command in commands:
            access(command.instruction, **command.fields)
        bit = next(f"{done}{used[name]}" for name, done in DONE.items() if name in used)
        busy |= dict.fromkeys(used.items(), bit)
        groups |= {name: 1 - value for name, value in used.items()}
        results[f"layer{number}.bin"] = placed.result
    for bit in dict.fromkeys(busy.values()):
        finish(bit)
    for name, (address, image, *_) in results.items():
        trace.dump(address, len(image), Path(directory) / name)
    return trace.end(), {name: rest for name, (_, *rest) in results.items()}


def run(design, simulator, layers, timeout=600):
    """None when every layer matches, else what went wrong."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.bin"
        content, results = build_trace(design, layers, directory)
        path.write_bytes(content)
        try:
            done = subprocess.run([str(simulator), str(path)], capture_output=True, text=True, timeout=timeout, errors="replace", cwd=directory)
        except subprocess.TimeoutExpired:
            return f"no result after {timeout} s"
        for number, (name, (wanted, known, tolerance)) in enumerate(results.items()):
            if not (Path(directory) / name).exists():
                lines = (done.stdout + done.stderr).splitlines()
                return next((line for line in lines if "FAIL" in line or "rror" in line), f"exit {done.returncode}")
            found, wanted = (np.frombuffer(data, np.int8).astype(int) for data in ((Path(directory) / name).read_bytes(), wanted))
            if wrong := np.flatnonzero((np.abs(found - wanted) > tolerance) & (np.frombuffer(known, np.int8) != 0)).tolist():
                return (f"layer {number} ({layers[number].operation}): {len(wrong)} of {len(wanted)} bytes are wrong, the first at {wrong[0]}: "
                        f"{found[wrong[0]]} and not {wanted[wrong[0]]}")
    return None


def convolution(rows, columns, channel, kernel, window=(1, 1), stride=(1, 1), dilation=(1, 1), pad=(0, 0, 0, 0), kind="convolution", **more):
    """``pad`` has the lines above and the columns left of the input, then those below and right."""
    spans = [(size - 1) * step + 1 for size, step in zip(window, dilation)]
    out = [(length + pad[axis] + pad[axis + 2] - spans[axis]) // stride[axis] + 1 for axis, length in enumerate((rows, columns))]
    names = ("x_rows", "x_columns", "channel", "kernel", "kernel_row", "kernel_column", "stride_rows", "stride_columns", "dilation_rows",
             "dilation_columns", "pad_top", "pad_left", "row", "column")
    return Layer(kind, dict(zip(names, (rows, columns, channel, kernel, *window, *stride, *dilation, *pad[:2], *out))), **more)


def matmul(m, k, n, kind="matmul", **more):
    return Layer(kind, {"m": m, "k": k, "n": n}, **more)


def elements(kind, row, column, channel, **more):
    return Layer(kind, {"row": row, "column": column, "channel": channel}, **more)


def pool(kind, rows, columns, channel, window, stride=(1, 1), pad=(0, 0, 0, 0), **more):
    out = [(length + pad[axis] + pad[axis + 2] - window[axis]) // stride[axis] + 1 for axis, length in enumerate((rows, columns))]
    names = ("x_row", "x_column", "channel", "window_rows", "window_columns", "stride_rows", "stride_columns", "pad_top", "pad_left",
             "pad_bottom", "pad_right", "row", "column")
    return Layer(kind, dict(zip(names, (rows, columns, channel, *window, *stride, *pad, *out))), **more)


def drawn(design, seed, count=6):
    """Layers of any operation, whose sizes rarely fill a whole atom."""
    rng, found = np.random.default_rng([7, seed]), []
    for number in range(count):
        name = str(rng.choice(list(operations(design.isa))))
        rows, columns, channel = (int(size) for size in (*rng.integers(1, 9, 2), rng.integers(1, 40)))
        more = {"seed": 100 * seed + number, "gap": int(rng.choice([0, 0, 8, 24]))}
        if name.startswith("matmul"):
            found.append(matmul(rows * columns, channel, int(rng.integers(1, 40)), name, seed=more["seed"]))
        elif name.startswith("convolution"):
            window, pad = [int(rng.integers(1, min(size, 4) + 1)) for size in (rows, columns)], [int(size) for size in rng.integers(0, 3, 2)]
            found.append(convolution(rows, columns, channel, int(rng.integers(1, 40)), window, [int(s) for s in rng.integers(1, 4, 2)],
                                     pad=[min(p, w - 1) for p, w in zip(pad * 2, window * 2)], kind=name, **more))
        elif name.endswith("pool"):
            window = [int(rng.integers(1, min(size, 8) + 1)) for size in (rows, columns)]
            pad = [min(int(size), w - 1) for size, w in zip(rng.integers(0, 4, 4), window * 2)]
            found.append(pool(name, rows, columns, channel, window, [int(s) for s in rng.integers(1, 5, 2)], pad, **more))
        else:
            found.append(elements(name, rows, columns, channel, form=int(rng.integers(len(operations(design.isa)[name]["formats"]))), **more))
    return found


def cases(design):
    names = list(operations(design.isa))
    found = {
        "matrix product": [matmul(16, 32, 24)],
        "partial atoms": [matmul(5, 13, 11, "matmul_bias_relu")],
        "convolution": [convolution(9, 10, 20, 12, (3, 3), kind="convolution_bias_relu")],
        "tall kernel": [convolution(7, 6, 8, 9, (5, 2))],
        "padding": [convolution(9, 10, 20, 12, (3, 3), pad=(1, 1, 1, 1)), convolution(9, 7, 3, 9, (5, 4), pad=(2, 3, 1, 0))],
        "strides": [convolution(13, 12, 9, 10, (3, 2), (2, 3), pad=(1, 0, 1, 1)), convolution(16, 16, 8, 8, (1, 1), (8, 5))],
        "unused edge": [convolution(12, 13, 8, 8, (2, 2), (3, 4))],
        "dilation": [convolution(15, 14, 9, 7, (3, 3), dilation=(2, 3), pad=(2, 3, 2, 3))],
        "line gaps": [convolution(6, 7, 16, 8, (2, 2), gap=24)],
        "large biases": [matmul(6, 13, 20, "matmul_bias", bound=1 << 30),
                         convolution(5, 6, 9, 19, (2, 3), kind="convolution_bias_relu", bound=1 << 24)],
        "every bit of a bias": [matmul(1, 1024, 20, "matmul_bias", bound=100, scale=1.0, cancels=True),
                                convolution(6, 6, 128, 20, (6, 6), kind="convolution_bias", bound=100, scale=1.0, cancels=True)],
        "a scale for each kernel": [matmul(6, 20, 18, "matmul_per_channel", spread=spread, seed=spread) for spread in (0, 4, 9, 14, 20, 30)]
        + [convolution(6, 7, 10, 18, (2, 3), kind="convolution_per_channel_relu", spread=spread, gap=24) for spread in (3, 14)],
        "small scales and large biases": [
            matmul(6, 13, 20, "matmul_per_channel", bound=1 << bits, spread=10, seed=bits) for bits in (8, 24, 28, 30, 31)],
        "the largest scales": [matmul(16, 1, 9, "matmul_per_channel", bound=20, scale=1.0, spread=spread) for spread in (0, 2)],
        "one pixel": [matmul(1, 8, 12, "matmul_bias"), elements("add_per_channel", 1, 1, 20), elements("multiply_per_channel", 1, 1, 20)],
        "halves": [matmul(32, 8, 16, bound=4, scale=0.5), elements("scale", 4, 8, 16, scale=0.5), elements("scale", 4, 8, 16, scale=1.5)],
        "large scale": [elements("scale", 4, 4, 8, scale=300.0), elements("multiply", 4, 4, 8, scale=2.0**-20)],
        "two scales": [elements(name, 4, 8, 16, ratio=sign * 1.3 * 2.0**power, seed=power + 20) for power in range(-20, 15)
                       for name, sign in (("scaled_add", 1), ("scaled_add", -1), ("scaled_add_relu", 1))],
        "ends of a ratio": [elements("scaled_add", 4, 8, 16, ratio=ratio, scale=scale) for ratio, scale in (
            (0.0, 1.0), (2.0**-23, 1.0), (2.0**-9, 0.5), (32767.0, 2.0**-15), (-32767.0, 2.0**-15), (1.0, 0.5), (-1.0, 0.5), (0.5, 1.0),
            (2.0**-9, 2.0**-26))],
        "several banks": [convolution(16, 17, 32, 24, (3, 3))],
        "last bank": [convolution(6, 6, 16, 8, (3, 3), banks=(31, 1))],
        "kernels larger than the CBUF": [matmul(2, 1024, 256, banks=(1, 16)), matmul(4, 64, 16), matmul(4, 64, 16)],
        "wide images": [pool("max_pool", 4, 2048, 8, (2, 2), (2, 2)), pool("max_pool", 9, 128, 8, (8, 1)), elements("scale", 2, 8192, 8)],
        "every element-wise operation": [elements(name, 3, 5, 12, form=form, seed=form) for name in names
                                         if operations(design.isa)[name]["unit"] == "sdp" for form in range(len(operations(design.isa)[name]["formats"]))],
        "every product": [matmul(6, 20, 18, name) for name in names if name.startswith("matmul")]
        + [convolution(6, 7, 10, 18, (2, 3), kind=name) for name in names if name.startswith("convolution")],
        **{f"{name}": [pool(name, 9, 11, 13, (3, 2), (2, 1), (1, 1, 1, 0)), pool(name, 8, 8, 8, (8, 8)), pool(name, 7, 9, 5, (2, 5), (2, 3)),
                       pool(name, 12, 5, 16, (1, 1), (3, 2))] for name in names if name.endswith("pool")},
    }
    return found | {f"any layers {seed}": drawn(design, seed) for seed in range(12)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hw", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", nargs="*", help="names of cases")
    args = parser.parse_args()
    design = load_design(SPEC)
    print(f"{check_registers(design, args.hw)} instructions are exactly the registers of the hardware")
    simulator, failed = args.build.resolve() / "bin/nvdla-cmod", 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as workers:
        runs = {case: workers.submit(run, design, simulator, layers) for case, layers in cases(design).items()
                if not args.only or case in args.only}
        for case, result in runs.items():
            failed += result.result() is not None
            print(f"{case:30} {result.result() or 'match'}", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
