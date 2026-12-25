"""Check the NVDLA ISA against its hardware: the generated register file, the C model and the RTL.

    python examples/designs/nvdla/sims/check_isa.py --hw HW_CHECKOUT --build PREFIX

HW_CHECKOUT and PREFIX are the arguments sims/build.sh was run with. Every instruction must name a
real register field. Then small INT8 convolutions are encoded with the ISA, written to one trace
file each, run on both simulators, and compared with an integer convolution computed here.
"""

import argparse
import concurrent.futures
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from merlin.contracts import load_design
from merlin.contracts.isa import encode

SPEC = Path(__file__).resolve().parents[1] / "spec"
FEATURES, WEIGHTS, OUTPUTS = 0x80000000, 0x90000000, 0xA0000000
ATOM, BANK_BYTES = 8, 4096


def check_registers(design, hw):
    """Each instruction's address and operands exist, with the same bits, in the generated register file."""
    path = Path(hw) / "outdir/nv_small/spec/manual/opendla.py"
    module = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location("opendla", path))
    spec.loader.exec_module(module)
    by_address = {}
    for block, registers in module.registers.items():
        for name in registers["register_list"]:
            by_address[registers[name]["addr"]] = (block.removeprefix("NVDLA_"), name.removesuffix("_0"), registers[name])
    for row in design.isa["instructions"]:
        block, name, register = by_address[(row["match"] & 0xFFFF) << 2]
        if row["id"].replace("_READ_", "_") != f"{block}_{name}":
            raise ValueError(f"{row['id']} has the address of {block}_{name}")
        if row["match"] >> 48 & 1:
            data = 0
            for field in row["operands"]:
                data |= ((1 << field["width"]) - 1) << (field["offset"] - 16)
            data |= row["match"] >> 16 & 0xFFFFFFFF
            if data & ~register["write_mask"]:
                raise ValueError(f"{row['id']} writes bits {data & ~register['write_mask']:#x} that {block}_{name} lacks")
        spans = {(register[f]["lsb"], register[f]["size"]) for f in register["field_list"]}
        for field in row["operands"]:
            # A two-bit operand covers the bits of both register groups.
            low, width = field["offset"] - 16, field["width"]
            pair = field.get("unit") == "register_group_mask" and {(low, 1), (low + 1, 1)} <= spans
            if (low, width) not in spans and not pair:
                raise ValueError(f"{row['id']}.{field['name']}: no such field in {block}_{name}")
    return len(design.isa["instructions"])


@dataclass(frozen=True)
class Layer:
    """An unpadded INT8 convolution with stride 1. Tensors are (height, width, channels)."""
    height: int
    width: int
    channels: int
    kernel_height: int
    kernel_width: int
    kernels: int
    offset: int = 0
    scale: int = 1
    shift: int = 0
    line_gap: int = 0  # unused bytes after each input line
    data_banks: int = 0
    seed: int = 1
    bound: int = 128

    @property
    def out_height(self):
        return self.height - self.kernel_height + 1

    @property
    def out_width(self):
        return self.width - self.kernel_width + 1

    def tensors(self):
        draw = random.Random(self.seed)
        value = lambda: draw.randrange(-self.bound, self.bound)
        data = [[[value() for _ in range(self.channels)] for _ in range(self.width)] for _ in range(self.height)]
        weights = [[[[value() for _ in range(self.channels)] for _ in range(self.kernel_width)]
                    for _ in range(self.kernel_height)] for _ in range(self.kernels)]
        return data, weights

    def expected(self, data, weights):
        def output(y, x, kernel):
            total = sum(kernel[j][i][c] * data[y + j][x + i][c] for j in range(self.kernel_height)
                        for i in range(self.kernel_width) for c in range(self.channels))
            total = (total - self.offset) * self.scale
            half = 1 << self.shift >> 1
            rounded = (abs(total) + half) >> self.shift
            return max(-128, min(127, rounded if total >= 0 else -rounded))
        return [[[output(y, x, kernel) for kernel in weights] for x in range(self.out_width)]
                for y in range(self.out_height)]


def surfaces(tensor, line_bytes):
    """Channels in groups of eight: one surface per group, and one atom per position."""
    height, width, channels = len(tensor), len(tensor[0]), len(tensor[0][0])
    image = bytearray(line_bytes * height * -(-channels // ATOM))
    for y in range(height):
        for x in range(width):
            for c, value in enumerate(tensor[y][x]):
                image[(c // ATOM * height + y) * line_bytes + x * ATOM + c % ATOM] = value & 0xFF
    return bytes(image)


def pack_weights(layer, weights):
    """Groups of eight kernels. Inside a group: channel atoms, then lines, then columns, then kernels.

    The size is exact to 8 bytes. NVDLA frees only the entries it reads, so padding left in the
    convolution buffer would shift the weights of the next layer.
    """
    image = bytearray()
    for first in range(0, layer.kernels, ATOM):
        for c in range(0, layer.channels, ATOM):
            for y in range(layer.kernel_height):
                for x in range(layer.kernel_width):
                    for kernel in weights[first:first + ATOM]:
                        image += bytes(value & 0xFF for value in kernel[y][x][c:c + ATOM])
    return bytes(image).ljust(-(-len(image) // ATOM) * ATOM, b"\0")


def program(layer, weight_bytes, group, base):
    """The (instruction, operands) that configure and launch one layer on a register group."""
    line = layer.width * ATOM + layer.line_gap
    entries = layer.width * -(-layer.channels // ATOM)
    data_banks = layer.data_banks or -(-entries * layer.height * ATOM // BANK_BYTES)
    weight_banks = -(-weight_bytes // BANK_BYTES)
    if data_banks + weight_banks > 32:
        raise ValueError("the layer does not fit in the convolution buffer")
    banks = {"data_banks": data_banks - 1, "weight_banks": weight_banks - 1}
    data_size = {"width": layer.width - 1, "height": layer.height - 1}
    out_size = {"width": layer.out_width - 1, "height": layer.out_height - 1}
    channels, kernels = {"channels": layer.channels - 1}, {"channels": layer.kernels - 1}
    out_line = layer.out_width * ATOM
    blocks = {
        "SDP": {
            "D_DATA_CUBE_WIDTH": {"width": layer.out_width - 1}, "D_DATA_CUBE_HEIGHT": {"height": layer.out_height - 1},
            "D_DATA_CUBE_CHANNEL": kernels, "D_DST_BASE_ADDR_LOW": {"address": OUTPUTS + base},
            "D_DST_LINE_STRIDE": {"stride": out_line}, "D_DST_SURFACE_STRIDE": {"stride": out_line * layer.out_height},
            "D_FEATURE_MODE_CFG": {}, "D_DST_DMA_CFG": {}, "D_CVT_OFFSET": {"offset": layer.offset & 0xFFFFFFFF},
            "D_CVT_SCALE": {"scale": layer.scale & 0xFFFF}, "D_CVT_SHIFT": {"shift": layer.shift},
        },
        "CACC": {"D_MISC_CFG": {}, "D_DATAOUT_SIZE_0": out_size, "D_DATAOUT_SIZE_1": kernels},
        "CMAC_B": {"D_MISC_CFG": {}},
        "CMAC_A": {"D_MISC_CFG": {}},
        "CSC": {
            "D_MISC_CFG": {}, "D_DATAIN_SIZE_EXT_0": data_size, "D_DATAIN_SIZE_EXT_1": channels,
            "D_ENTRY_PER_SLICE": {"entries": entries - 1},
            "D_WEIGHT_SIZE_EXT_0": {"width": layer.kernel_width - 1, "height": layer.kernel_height - 1},
            "D_WEIGHT_SIZE_EXT_1": {**channels, "kernels": layer.kernels - 1},
            "D_DATAOUT_SIZE_0": out_size, "D_DATAOUT_SIZE_1": kernels,
            "D_ATOMICS": {"atoms": layer.out_width * layer.out_height - 1}, "D_RELEASE": {"lines": layer.height - 1},
            "D_BANK": banks,
        },
        "CDMA": {
            "D_MISC_CFG": {}, "D_DATAIN_SIZE_0": data_size, "D_DATAIN_SIZE_1": channels, "D_DAIN_RAM_TYPE": {},
            "D_DAIN_ADDR_LOW_0": {"address": FEATURES + base}, "D_LINE_STRIDE": {"stride": line},
            "D_SURF_STRIDE": {"stride": line * layer.height},
            "D_DAIN_MAP": {"line_packed": int(not layer.line_gap)},
            "D_ENTRY_PER_SLICE": {"entries": entries - 1},
            "D_WEIGHT_SIZE_0": {"kernel_bytes": layer.kernel_height * layer.kernel_width * layer.channels - 1},
            "D_WEIGHT_SIZE_1": {"kernels": layer.kernels - 1}, "D_WEIGHT_RAM_TYPE": {},
            "D_WEIGHT_ADDR_LOW": {"address": WEIGHTS + base}, "D_WEIGHT_BYTES": {"bytes": weight_bytes}, "D_BANK": banks,
        },
    }
    for block, registers in blocks.items():
        yield f"{block}_S_POINTER", {"producer": group}
        for register, operands in registers.items():
            yield f"{block}_{register}", operands
    for block in blocks:
        yield f"{block}_D_OP_ENABLE", {}


class Trace:
    """The trace.bin commands both players read (verif/verilator/nvdla.cpp)."""

    def __init__(self, design):
        self.modes, self.data = design.isa["instructions"], bytearray()

    def load(self, address, image):
        self.data += struct.pack("<BII", 5, address, len(image)) + image

    def issue(self, name, operands):
        request = encode(self.modes, name, operands)
        self.data += struct.pack("<BII", 2, request & 0xFFFF, request >> 16 & 0xFFFFFFFF)

    def poll(self, name, mask, value):
        request = encode(self.modes, name, {})
        self.data += struct.pack("<BIII", 3, request & 0xFFFF, mask, value)

    def wait(self):
        self.data += b"\x01"

    def compare(self, address, expected, path):
        path = str(path).encode()
        self.data += struct.pack("<BII", 4, address, len(expected)) + expected + struct.pack("<I", len(path)) + path

    def end(self):
        return bytes(self.data) + b"\xff"


def build_trace(design, layers, dump):
    """Run the layers one after another. Layer n uses register group n mod 2."""
    trace = Trace(design)
    trace.issue("GLB_S_INTR_MASK", {})
    trace.poll("CDMA_READ_S_CBUF_FLUSH_STATUS", 1, 1)
    for index, layer in enumerate(layers):
        data, weights = layer.tensors()
        base, group = index << 20, index % 2
        image = pack_weights(layer, weights)
        expected = surfaces(layer.expected(data, weights), layer.out_width * ATOM)
        trace.load(FEATURES + base, surfaces(data, layer.width * ATOM + layer.line_gap))
        trace.load(WEIGHTS + base, image)
        trace.load(OUTPUTS + base, b"\xa5" * len(expected))
        for name, operands in program(layer, len(image), group, base):
            trace.issue(name, operands)
        trace.wait()
        trace.poll("GLB_READ_S_INTR_STATUS", 3, 1 << group)
        trace.issue("GLB_S_INTR_STATUS", {"sdp_done": 1 << group})
        trace.poll("GLB_READ_S_INTR_STATUS", 3, 0)  # the interrupt line is low before the next wait
        trace.compare(OUTPUTS + base, expected, Path(dump) / f"layer{index}.bin")
    return trace.end()


def random_layers(seed, count=4):
    """A sequence of small layers whose sizes rarely fill a whole atom."""
    draw = random.Random(seed)
    layers = []
    for index in range(count):
        height, width = draw.randint(1, 3), draw.randint(1, 3)
        layers.append(Layer(height + draw.randint(0, 5), width + draw.randint(0, 5), draw.randint(1, 40), height, width,
                            draw.randint(1, 40), shift=draw.randint(6, 11), seed=seed * count + index))
    return layers


CASES = {
    "dot_product": [Layer(1, 1, 8, 1, 1, 1, shift=6)],
    "matrix_product": [Layer(1, 16, 32, 1, 1, 24, shift=9)],                       # 16x32 by 32x24
    "partial_atoms": [Layer(1, 5, 13, 1, 1, 11, shift=8)],
    "convolution": [Layer(9, 10, 20, 3, 3, 12, shift=10)],
    "tall_kernel": [Layer(7, 6, 8, 5, 2, 9, shift=9)],
    "line_gaps": [Layer(6, 7, 16, 2, 2, 8, shift=9, line_gap=24)],
    "scaled_output": [Layer(4, 6, 16, 1, 1, 16, offset=-777, scale=-301, shift=17)],
    "rounding_halves": [Layer(1, 32, 8, 1, 1, 16, shift=1, bound=4)],
    "several_banks": [Layer(16, 17, 32, 3, 3, 24, shift=11)],                      # 3 for data, 2 for weights
    "last_bank": [Layer(6, 6, 16, 3, 3, 8, shift=9, data_banks=31)],
    **{f"random_layers_{seed}": random_layers(seed) for seed in range(4)},
}


def run(design, simulator, layers, timeout=300):
    """None when every layer matches, else the first line that says what went wrong."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.bin"
        path.write_bytes(build_trace(design, layers, directory))
        try:
            done = subprocess.run([str(simulator), str(path)], capture_output=True, text=True, timeout=timeout,
                                  errors="replace", cwd=directory)  # the C model writes debug files
        except subprocess.TimeoutExpired:
            return f"no result after {timeout} s"
    if done.returncode == 0 and "*** PASS" in done.stdout:
        return None
    lines = (done.stdout + done.stderr).splitlines()
    return next((line for line in lines if "FAIL" in line or "atal" in line or "rror" in line), f"exit {done.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hw", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    design = load_design(SPEC)
    print(f"{check_registers(design, args.hw)} instructions match the generated register file")
    simulators = {"C model": args.build.resolve() / "bin/nvdla-cmod", "RTL": args.build.resolve() / "bin/nvdla-rtl"}
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        runs = {(case, name): pool.submit(run, design, path, layers)
                for case, layers in CASES.items() for name, path in simulators.items()}
        for (case, name), result in runs.items():
            failed += result.result() is not None
            print(f"{case:18} {name:8} {result.result() or 'match'}")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
