"""Run one Atlas device image on Penguin and compare the memory it leaves with the expected outputs.

``merlin oot grade-images`` calls :func:`check`. The rules for an image and its ``abi.json`` are in ``../image.md``. Registers, VMEM,
the DMA base and all DRAM around the inputs start with random bits that follow from the image and its inputs.
"""

import json
import struct
import subprocess
from math import prod
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.contracts.isa import encode
from merlin.contracts.numerics.data_format import BF16, E4M3

SCHEMA = "atlas.oot.tile-abi.v1"
SIDE = 32
KINDS = {"fp8_e4m3fn": E4M3, "bf16": BF16}
LAYOUTS = {("fp8_e4m3fn", "row_major"), ("bf16", "row_major"), ("bf16", "bf16_column_halves")}
ALONG = {"rows": 0, "columns": 1}
DRAM = 0x8000_0000, 1 << 32
ALIGNMENT = 32
LARGEST_FRAME = 1 << 26
MARGIN = 4096
MAX_CYCLES = 50_000_000


class Buffer:
    """One input or output in DRAM: 32x32 tiles, one after the other, that hold a vector, a matrix or several matrices of
    any size."""

    def __init__(self, row, where, index, kind):
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected an object, got {row!r}")
        dtype, self.layout, self.along = (str(row.get(key)) for key in ("dtype", "layout", "along"))
        self.shape, self.index, self.address, element = kind.get_shape(), index, row.get("address"), KINDS.get(dtype)
        if row.get("index") != index:
            raise ValueError(f"{where}: expected index {index}, got {row.get('index')}")
        if element is None or element.mlir != str(kind.element_type) or (dtype, self.layout) not in LAYOUTS:
            raise ValueError(f"{where}: {dtype} with the layout {self.layout} is no layout for {kind.element_type}")
        if len(self.shape) == 1 and self.along not in ALONG or not 1 <= len(self.shape) <= 3:
            raise ValueError(f"{where}: the program has {kind}; a vector says whether it runs along the rows or the columns")
        whole = list(self.shape) if len(self.shape) > 1 else [SIDE, SIDE]
        if len(self.shape) == 1:
            whole[ALONG[self.along]] = self.shape[0]
        self.whole = (1, *whole)[-3:]
        self.grid = [self.whole[0], *(-(-size // SIDE) for size in self.whole[1:])]
        self.tiles = self.grid[-len(whole):]
        self.dtype = np.dtype(f"<u{element.bits // 8}")
        self.size = prod(self.grid) * SIDE * SIDE * self.dtype.itemsize
        if row.get("tiles", [1, 1]) != self.tiles or row.get("bytes") != self.size:
            raise ValueError(f"{where}: {kind} takes tiles {self.tiles} and {self.size} bytes, "
                             f"abi.json says {row.get('tiles', [1, 1])} and {row.get('bytes')}")
        if type(self.address) is not int or self.address % ALIGNMENT or not DRAM[0] <= self.address <= DRAM[1] - self.size:
            raise ValueError(f"{where}: address {self.address!r} is not a multiple of {ALIGNMENT} in DRAM")
        try:
            self.fill = element.encode(float(row.get("fill", 0)))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{where}: fill {row['fill']!r} is not a number") from error

    def to_memory(self, data):
        """The bytes in DRAM of a tensor, whose bytes come row by row."""
        value = np.frombuffer(data, self.dtype).reshape(self.shape)
        if self.along in ALONG and len(self.shape) == 1:
            value = np.broadcast_to(np.expand_dims(value, 1 - ALONG[self.along]), self.whole[1:])
        matrices, rows, columns = self.grid
        full = np.full((matrices, rows * SIDE, columns * SIDE), self.fill, self.dtype)
        full[:, :self.whole[1], :self.whole[2]] = value
        tiles = full.reshape(matrices, rows, SIDE, columns, SIDE).swapaxes(2, 3)
        if self.layout == "bf16_column_halves":
            tiles = tiles.reshape(*self.grid, SIDE, 2, SIDE // 2).swapaxes(3, 4)
        return tiles.tobytes()

    def from_memory(self, data):
        """The bytes of the tensor, row by row. What is in the rest of a tile does not matter."""
        tiles = np.frombuffer(data, self.dtype)
        if self.layout == "bf16_column_halves":
            tiles = tiles.reshape(*self.grid, 2, SIDE, SIDE // 2).swapaxes(3, 4)
        matrices, rows, columns = self.grid
        full = tiles.reshape(*self.grid, SIDE, SIDE).swapaxes(2, 3).reshape(matrices, rows * SIDE, columns * SIDE)
        value = full[:, :self.whole[1], :self.whole[2]]
        return (value if len(self.shape) > 1 else value[0].take(0, 1 - ALONG[self.along])).tobytes()


def buffers(abi, kind, types):
    """Every input or output, after the checks of its declaration."""
    rows = abi.get(kind)
    if not isinstance(rows, list) or len(rows) != len(types):
        declared = len(rows) if isinstance(rows, list) else "no list of"
        raise ValueError(f"abi.json declares {declared} {kind}, the program has {len(types)}")
    return [Buffer(row, f"{kind}[{index}]", index, typ) for index, (row, typ) in enumerate(zip(rows, types, strict=True))]


class Scratch:
    """Memory in DRAM that the image may use for itself. It holds random bits before the run."""

    def __init__(self, row, where):
        self.address, self.size = (row.get(key) if isinstance(row, dict) else None for key in ("address", "bytes"))
        if (type(self.address) is not int or type(self.size) is not int or self.address % ALIGNMENT or self.size <= 0
                or not DRAM[0] <= self.address <= DRAM[1] - self.size):
            raise ValueError(f"{where}: expected an address, a multiple of {ALIGNMENT} in DRAM, and a positive number of bytes")


def _prologue(design, rng):
    """Instructions behind the image that leave a random DMA base and go to its first word."""
    zero = {"rd": 0, "rs1": 0, "immediate": 0}
    return b"".join(struct.pack("<I", encode(design.isa["instructions"], name, operands)) for name, operands in (
        ("ADDI", {**zero, "rd": 1, "immediate": int(rng.integers(1, 1 << 11))}),
        ("DMA_CONFIG_ANY", {"channel": 0, "host_base_register": 1}), ("JALR", zero), ("ADDI", zero)))


def _unfinished(trace: Path):
    """DMA instructions that were still at work when the image halted, from the trace."""
    names, halted, late = {}, False, []
    with trace.open() as lines:
        for line in lines:
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "L" and fields[2] == "0":
                names[fields[1]] = fields[3].strip()
            elif fields[0] == "R":
                name = names.get(fields[1], "")
                if halted and "dma." in name:
                    late.append(name)
                halted |= name.endswith(": ecall")
    return late


def check(image, arguments, goldens, destination, *, judge, runner, runner_sha256, interlocked=False, timeout=120, design,
          signature):
    """Run the image once. The result has ``passed``, ``summary`` with the first problem, and the device cycles.

    ``judge(index, data)`` says what is wrong with the bytes of an output, or None."""
    runner = Path(runner).resolve(strict=True)
    if sha256_file(runner) != runner_sha256:
        raise ValueError("this is not the Penguin binary that the panel selects")
    abi, code = image.abi, image.code
    capacity = design.software["configuration"]["imem_bytes"]
    if image.record["device_image"].get("format") != "raw-le32" or len(code) % 4:
        raise ValueError("Atlas takes images of the format raw-le32")
    if len(code) > capacity:
        raise ValueError(f"the image has {len(code)} bytes, the instruction memory {capacity}")
    if abi.get("schema") != SCHEMA:
        raise ValueError(f"abi.json needs the schema {SCHEMA}")
    inputs = buffers(abi, "inputs", signature.inputs.data)
    outputs = buffers(abi, "outputs", signature.outputs.data)
    if not isinstance(memory := abi.get("scratch", []), list):
        raise ValueError(f"abi.json: scratch is a list, not {memory!r}")
    scratch = [Scratch(row, f"scratch[{index}]") for index, row in enumerate(memory)]
    ranges = sorted((buffer.address, buffer.address + buffer.size) for buffer in inputs + outputs + scratch)
    if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
        raise ValueError("two buffers of abi.json overlap")
    base, end = max(DRAM[0], ranges[0][0] - MARGIN), min(DRAM[1], ranges[-1][1] + MARGIN)
    if end - base > LARGEST_FRAME:
        raise ValueError(f"the buffers of abi.json are more than {LARGEST_FRAME} bytes apart")

    seed = int(sha256_bytes(code + b"".join(arguments))[:15], 16)
    rng = np.random.default_rng(seed)
    initial = np.frombuffer(rng.bytes(end - base), np.uint8).copy()
    for buffer, data in zip(inputs, arguments, strict=True):
        initial[buffer.address - base:][:buffer.size] = np.frombuffer(buffer.to_memory(data), np.uint8)
    kept = np.ones(len(initial), bool)
    for buffer in outputs + scratch:
        kept[buffer.address - base:][:buffer.size] = False

    destination = Path(destination).resolve()
    destination.mkdir(parents=True)
    names = "program.bin", "dram.bin", "vmem.bin", "final.bin", "report.json", "trace.log"
    paths = {name: destination / name for name in names}
    words = len(code) // 4
    prologue = _prologue(design, rng)
    paths["program.bin"].write_bytes(code + prologue)
    paths["dram.bin"].write_bytes(initial.tobytes())
    paths["vmem.bin"].write_bytes(rng.bytes(design.software["memories"]["vmem"]["bytes"]))
    argv = [str(runner), str(paths["program.bin"]), "--seed", str(seed % (1 << 31)), "--max-cycles", str(MAX_CYCLES),
            "--dram", f"{paths['dram.bin']}@{base}", "--vmem", f"{paths['vmem.bin']}@0",
            "--dump-dram", f"{paths['final.bin']}@{base}:{len(initial)}", "--json", str(paths["report.json"]),
            "-o", str(paths["trace.log"])]
    if len(code) + len(prologue) <= capacity:
        argv += ["--pc", str(words)]
    if interlocked:
        argv.append("--interlocked")
    with (destination / "penguin.log").open("w") as log:
        run = subprocess.run(argv, cwd=destination, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             timeout=timeout)
    report = json.loads(paths["report.json"].read_text()) if paths["report.json"].is_file() else {}
    final = np.fromfile(paths["final.bin"], np.uint8) if paths["final.bin"].is_file() else np.zeros(0, np.uint8)

    problem = None
    if report.get("hardware") != "atlas" or report.get("numerics") != "rtl":
        problem = "Penguin has to be built for Atlas with the arithmetic of the RTL"
    elif report.get("stop") != "halt" or report.get("halt") != "ecall" or run.returncode:
        problem = report.get("error") or f"the image did not reach ECALL ({report.get('stop')}, {report.get('halt')})"
    elif late := _unfinished(paths["trace.log"]):
        problem = f"the image halts before its DMA transfers are complete: {', '.join(late[:4])}"
    elif stray := _stray(report["dma"], outputs + scratch):
        problem = f"a DMA store writes outside of the outputs and the scratch memory: {stray}"
    elif final.shape != initial.shape:
        problem = "Penguin did not write the final memory"
    else:
        wrong = [judge(buffer.index, buffer.from_memory(final[buffer.address - base:][:buffer.size].tobytes()))
                 for buffer in outputs]
        problem = next(filter(None, wrong), None)
        if problem is None and (changed := np.flatnonzero((final != initial) & kept)).size:
            problem = f"the image changed DRAM outside of its outputs, first at {base + int(changed[0]):#x}"
    for name in ("dram.bin", "vmem.bin", "trace.log"):
        if problem is None:
            paths[name].unlink()
    result = {"passed": problem is None, "summary": problem or "right", "cycles": None if problem else report["cycles"],
              "interlocked": interlocked, "runner_sha256": runner_sha256, "image_sha256": sha256_bytes(code),
              "words": words, "command": argv, "model": {key: value for key, value in report.items() if key != "dma"}}
    write_pretty_json(destination / "verification.json", result)
    return result


def _stray(transfers, buffers):
    for row in transfers:
        if row["op"] == "store" and not any(buffer.address <= row["addr"] and row["addr"] + row["bytes"]
                                            <= buffer.address + buffer.size for buffer in buffers):
            return f"{row['bytes']} bytes at {row['addr']:#x}"
    return None
