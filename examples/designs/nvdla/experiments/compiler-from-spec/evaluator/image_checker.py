"""Run one NVDLA device image on NVIDIA's C model and compare the memory it leaves with the expected outputs.

``merlin oot grade-images`` calls :func:`check`. The rules for an image and its ``abi.json`` are in ``../image.md``. All memory around
the inputs starts with random bits that follow from the image and its inputs.
"""

from importlib.util import module_from_spec, spec_from_file_location
from math import prod
from pathlib import Path
import re
import resource
import struct
import subprocess

import numpy as np

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.contracts.isa import decode


def _load(path):
    source = spec_from_file_location(f"nvdla_{path.stem}", path)
    module = module_from_spec(source)
    source.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
cmod, layers = _load(HERE.parents[2] / "sims/cmod.py"), _load(HERE / "layers.py")

SCHEMA = "nvdla.oot.cube-abi.v1"
FORMAT, WORD_BYTES = "raw-le64", 8
MEMORY = 0x8000_0000, 1 << 32
ALIGNMENT = 8
LARGEST_FRAME = 1 << 26
LARGEST_CONSTANTS = 1 << 16
MARGIN = 4096
TIMING_SCOPE = "requests"


def number(row, key, where, least=0, most=(1 << 32) - 1, step=1, default=None):
    """An integer of abi.json, after a check of its range."""
    value = row.get(key, default)
    if type(value) is not int or not least <= value <= most or value % step:
        raise ValueError(f"{where}: {key} is {value!r}, but has to be {f'a multiple of {step}' if step > 1 else 'an integer'} from {least} "
                         f"to {most}")
    return value


def objects(row, key, where):
    """The list of objects under a key of abi.json, each with its name for messages."""
    found = row.get(key, [])
    if not isinstance(found, list) or not all(isinstance(one, dict) for one in found):
        raise ValueError(f"{where}: {key} has to be a list of objects")
    return [(one, f"{key}[{position}]" if where == "abi.json" else f"{where}.{key}[{position}]") for position, one in enumerate(found)]


class Buffer:
    """A part of memory that abi.json declares."""

    def __init__(self, row, where):
        self.where, self.address = where, number(row, "address", where, MEMORY[0], step=ALIGNMENT)
        self.size = number(row, "bytes", where, 1)
        if self.address + self.size > MEMORY[1]:
            raise ValueError(f"{where} ends behind the last address {MEMORY[1] - 1:#x}")


class Constant(Buffer):
    """Bytes that the host writes before the image starts."""

    def __init__(self, row, where):
        try:
            self.data = np.frombuffer(bytes.fromhex(row.get("data")), np.uint8)
        except (TypeError, ValueError):
            raise ValueError(f"{where}: data has to be bytes in hexadecimal") from None
        super().__init__({**row, "bytes": len(self.data)}, where)


class Tensor(Buffer):
    """An input or an output in memory."""

    def __init__(self, row, where, types, *, output):
        super().__init__(row, where)
        self.index, kind = number(row, "index", where), "output" if output else "input"
        self.reads = [self.index]
        if self.index >= len(types):
            raise ValueError(f"{where}: the program has no {kind} {self.index}. It has {len(types)}")
        self.shape, self.bits, self.layout = types[self.index].get_shape(), types[self.index].element_type.bitwidth, row.get("layout")
        if self.layout not in ("strided", "kernels", "pairs")[:1 if output else 3]:
            raise ValueError(f"{where}: {self.layout!r} is no layout of an {kind}")
        if self.layout != "pairs" and str(types[self.index].element_type) == "f32":
            raise ValueError(f"{where}: input {self.index} has scales in FP32. NVDLA only reads them as pairs, together with a bias")
        self.dtype, self.fill = np.dtype(f"<i{self.bits // 8}"), number(row, "fill", where, -128, 255, default=0) & 0xFF
        if self.layout == "strided":
            self._strided(row, output)
        elif self.layout == "kernels":
            self._kernels(row)
        else:
            self._pairs(row, types)

    def _strided(self, row, output):
        """``places`` gets the offset of every element, and ``copies`` the distances at which it is repeated."""
        self.half = row.get("half")
        if self.half not in (None, "low", "high") or self.half and (output or self.bits != 32):
            raise ValueError(f"{self.where}: half is {self.half!r}. Only an INT32 input has it, and it is low or high")
        stored = number(row, "bits", self.where, default=16 if self.half else self.bits)
        if stored != self.bits and (output or stored != 16):
            raise ValueError(f"{self.where}: {stored} bits for int{self.bits}. Only an input can have others than its tensor, namely 16")
        if self.bits == 32 and (stored == 16) != bool(self.half):
            raise ValueError(f"{self.where}: 16 bits are one half of an INT32 number, and half has to say which one, low or high")
        if output and "repeat" in row:
            raise ValueError(f"{self.where}: an output has no repeat")
        self.stored, self.places, self.copies = np.dtype(f"<i{stored // 8}"), np.zeros(self.shape, np.int64), np.zeros(1, np.int64)
        for term, where in objects(row, "terms", self.where):
            axis = number(term, "axis", where)
            if axis >= len(self.shape):
                raise ValueError(f"{where}: the tensor has the shape {list(self.shape)} and no axis {axis}")
            steps = np.arange(self.shape[axis]) // number(term, "divide", where, 1, default=1)
            steps = steps % number(term, "modulo", where, 1, default=(1 << 32) - 1) * number(term, "stride", where)
            self.places += steps.reshape([-1 if one == axis else 1 for one in range(len(self.shape))])
        for one, where in objects(row, "repeat", self.where):
            count, stride = number(one, "count", where, 1), number(one, "stride", where)
            if self.places.size * len(self.copies) * count > self.size:
                raise ValueError(f"{where}: so many copies do not fit into {self.size} bytes")
            self.copies = (self.copies[:, None] + np.arange(count) * stride).ravel()
        end = int(self.places.max() + self.copies.max()) + self.stored.itemsize
        if end > self.size:
            raise ValueError(f"{self.where}: its last element ends at byte {end}, but it has {self.size} bytes")
        self._distinct()

    def _bytes(self, byte):
        """The offsets of one byte of every element, one row for each element."""
        return self.places.reshape(-1, 1) + self.copies + byte

    def _distinct(self):
        owner, elements = np.zeros(self.size, np.int32), np.arange(self.places.size, dtype=np.int32)[:, None]
        for byte in range(self.stored.itemsize):
            owner[self._bytes(byte)] = elements
        for byte in range(self.stored.itemsize):
            if (lost := np.argwhere(owner[self._bytes(byte)] != elements)).size:
                place = int(self._bytes(byte)[tuple(lost[0])])
                one, other = ([int(i) for i in np.unravel_index(element, self.shape)] for element in (lost[0][0], owner[place]))
                raise ValueError(f"{self.where}: the elements {one} and {other} both use byte {place}")

    def _kernels(self, row):
        self.axes, rank = row.get("axes"), len(self.shape)
        if not isinstance(self.axes, list) or len(self.axes) != 4 or self.bits != 8 or (
                sorted(axis for axis in self.axes if axis is not None) != list(range(rank))):
            raise ValueError(f"{self.where}: kernels are int8, and axes has the axes of the tensor that are [kernel line, kernel column, "
                             f"channel, kernel], each of {list(range(rank))} once and null for the others. It is {self.axes!r}")
        if self.size < (needed := -(-prod(self.shape) // 8) * 8):
            raise ValueError(f"{self.where}: the kernels take {needed} bytes, but it has {self.size} bytes")

    def _pairs(self, row, types):
        scale, self.part = number(row, "scale", self.where, most=len(types) - 1), row.get("part")
        self.reads.append(scale)
        if self.part not in ("low", "high"):
            raise ValueError(f"{self.where}: part is {self.part!r}. Pairs are low, with mantissas, or high, with powers")
        if [str(types[index]) for index in self.reads] != [f"tensor<{prod(self.shape)}x{kind}>" for kind in ("i32", "f32")]:
            raise ValueError(f"{self.where}: pairs take an INT32 bias as index and as many FP32 scales as scale, but the inputs are "
                             f"{types[self.index]} and {types[scale]}")
        if self.size < (needed := 4 * prod(self.shape)):
            raise ValueError(f"{self.where}: the pairs take {needed} bytes, but it has {self.size} bytes")

    def to_memory(self, data, scales=None):
        """The bytes in memory of a tensor, whose bytes come row by row. Pairs also need the bytes of the ``scales``."""
        value, memory = np.frombuffer(data, self.dtype).reshape(self.shape), np.full(self.size, self.fill, np.uint8)
        if self.layout == "kernels":
            value = value.transpose([axis for axis in self.axes if axis is not None])
            packed = cmod.kernels(value.reshape([1 if axis is None else self.shape[axis] for axis in self.axes]))
            memory[:len(packed)] = np.frombuffer(packed, np.uint8)
            return memory
        if self.layout == "pairs":
            packed = cmod.pairs(value, np.frombuffer(scales, "<f4"))[self.part == "high"].tobytes()
            memory[:len(packed)] = np.frombuffer(packed, np.uint8)
            return memory
        if self.half:
            low = value.astype(np.int16)
            value = low if self.half == "low" else (value - low) >> 16
        stored = value.astype(self.stored).reshape(-1, 1).view(np.uint8)
        for byte in range(self.stored.itemsize):
            memory[self._bytes(byte)] = stored[:, byte:byte + 1]
        return memory

    def from_memory(self, memory):
        """The bytes of the tensor, row by row."""
        return np.concatenate([memory[self._bytes(byte)] for byte in range(self.stored.itemsize)], 1).tobytes()


def buffers(abi, signature):
    """The inputs, outputs, constants and scratch memory of abi.json, after the checks of their declarations."""
    if abi.get("schema") != SCHEMA:
        raise ValueError(f"abi.json needs the schema {SCHEMA}")

    inputs = [Tensor(*one, signature.inputs.data, output=False) for one in objects(abi, "inputs", "abi.json")]
    outputs = [Tensor(*one, signature.outputs.data, output=True) for one in objects(abi, "outputs", "abi.json")]
    constants = [Constant(*one) for one in objects(abi, "constants", "abi.json")]
    scratch = [Buffer(*one) for one in objects(abi, "scratch", "abi.json")]
    if missing := set(range(len(signature.inputs.data))) - {index for buffer in inputs for index in buffer.reads}:
        raise ValueError(f"abi.json: no entry of inputs has the index {min(missing)}")
    if sorted(buffer.index for buffer in outputs) != list(range(len(signature.outputs.data))):
        raise ValueError(f"abi.json: outputs needs exactly one entry for each of the {len(signature.outputs.data)} results")
    if (total := sum(buffer.size for buffer in constants)) > LARGEST_CONSTANTS:
        raise ValueError(f"abi.json: the constants have {total} bytes, but {LARGEST_CONSTANTS} are allowed")
    ordered = sorted([*inputs, *outputs, *constants, *scratch], key=lambda buffer: buffer.address)
    for one, other in zip(ordered, ordered[1:]):
        if one.address + one.size > other.address:
            raise ValueError(f"abi.json: {one.where} and {other.where} overlap at {other.address:#x}")
    if ordered[-1].address + ordered[-1].size - ordered[0].address > LARGEST_FRAME:
        raise ValueError(f"abi.json: {ordered[0].where} and {ordered[-1].where} do not lie within {LARGEST_FRAME} bytes")
    return inputs, outputs, constants, scratch


def follow(design, requests):
    """The layers of an image up to some request."""
    found = layers.Layers(design)
    for word, (name, fields) in enumerate(requests):
        found.step(word, name, fields)
    return found


def trace_of(words, requests, base, before):
    """The commands for the C model: load the memory, make the requests, and write the memory to final.bin. Before every wait the
    number of its word goes to reached.bin."""
    trace = cmod.Trace()
    trace.load(base, before)
    for word, request in enumerate(words):
        if is_wait(requests[word]):
            mark = struct.pack("<I", word)
            trace.load(0, mark)
            trace.dump(0, len(mark), "reached.bin", mark)
        trace.request(request)
    trace.dump(base, len(before), "final.bin")
    return trace.end()


def is_wait(request):
    name, fields = request
    return "_READ_" in name and any(fields.values())


def stopped(log, reached, requests, busy, late):
    """Why the C model did not finish. ``busy(word)`` lists the blocks that are at work at a request, and ``late`` is the time limit
    if it ran out."""
    word = struct.unpack("<I", reached.read_bytes())[0] if reached.is_file() else 0
    if fatal := re.search(r"^Fatal: (.*)$|^(.*Assertion .* failed.*)$", log, re.MULTILINE):
        until = next((later for later in range(word + 1, len(requests)) if is_wait(requests[later])), len(requests))
        return (f"the C model stops between word {word} and word {until}: {(fatal[1] or fatal[2]).strip(' .')}. "
                f"Launched and not waited for: {busy(until)}")
    if not is_wait(requests[word]):
        return f"the C model did not finish: {log[-200:].strip()}"
    name, fields = requests[word]
    bits = ", ".join(bit for bit, value in fields.items() if value)
    state, answer = (f"still waits after {late} s", "has not returned") if late else ("waits forever", "never returns")
    return (f"word {word} {state}: {name} {answer} {bits}. Launched and not waited for: {busy(word)}")


def place_of(address, declared):
    """Where a changed byte is, for the author."""
    near = max((buffer for buffer in declared if buffer.address <= address), key=lambda buffer: buffer.address, default=None)
    if near is None:
        return f"{address:#x}, before the first buffer"
    inside = address < near.address + near.size
    return f"{address:#x}, " + ("in" if inside else f"{address - near.address - near.size} bytes after the end of") + f" {near.where}"


def check(image, arguments, goldens, destination, *, judge, runner, runner_sha256, interlocked=False, timeout=120, design,
          signature):
    """Run the image once. The result has ``passed``, and ``summary`` with the first problem and the first note. Only the C model decides
    whether an image passes. The ``notes`` name waits that the hardware needs, whose lack can be the reason of a problem. The C model has
    no time, so ``cycles`` is the number of requests (``TIMING_SCOPE``). ``interlocked`` has no meaning here: the host makes one request
    after the other.

    ``judge(index, data)`` says what is wrong with the bytes of an output, or None."""
    runner = Path(runner).resolve(strict=True)
    if sha256_file(runner) != runner_sha256:
        raise ValueError("this is not the C model that the panel selects")
    abi, code = image.abi, image.code
    if image.record["device_image"].get("format") != FORMAT or len(code) % WORD_BYTES:
        raise ValueError(f"NVDLA takes images of the format {FORMAT}")
    inputs, outputs, constants, scratch = buffers(abi, signature)
    declared = [*inputs, *outputs, *constants, *scratch]
    base = max(MEMORY[0], min(buffer.address for buffer in declared) - MARGIN)
    end = min(MEMORY[1], max(buffer.address + buffer.size for buffer in declared) + MARGIN)

    before = np.frombuffer(np.random.default_rng(int(sha256_bytes(code + b"".join(arguments))[:15], 16)).bytes(end - base),
                           np.uint8).copy()
    kept = np.ones(len(before), bool)
    for buffer, data in [*((one, one.to_memory(*(arguments[index] for index in one.reads))) for one in inputs),
                         *((one, one.data) for one in constants)]:
        before[buffer.address - base:][:buffer.size] = data
    for buffer in outputs + scratch:
        kept[buffer.address - base:][:buffer.size] = False

    words = np.frombuffer(code, "<u8").tolist()
    requests = [decode(design.isa["instructions"], word) for word in words]
    schedule = follow(design, requests)
    schedule.end()

    destination = Path(destination).resolve()
    destination.mkdir(parents=True)
    paths = {name: destination / name for name in ("trace.bin", "before.bin", "final.bin", "reached.bin", "cmod.log")}
    paths["trace.bin"].write_bytes(trace_of(words, requests, base, before.tobytes()))
    argv, late = [str(runner), str(paths["trace.bin"])], None
    with paths["cmod.log"].open("w") as log:
        try:
            subprocess.run(argv, cwd=destination, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                           preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
        except subprocess.TimeoutExpired:
            late = timeout
    for empty in destination.glob("*_cmod.dat"):
        empty.unlink()
    final = np.fromfile(paths["final.bin"], np.uint8) if paths["final.bin"].is_file() else np.zeros(0, np.uint8)
    found, problems = {}, []
    if final.shape == before.shape:
        found = {one.index: one.from_memory(final[one.address - base:][:one.size]) for one in outputs}
        wrong = {one: problem for one in outputs if (problem := judge(one.index, found[one.index]))}
        problems += [_unwritten(one, schedule.written) or problem for one, problem in wrong.items()]
        if (changed := np.flatnonzero((final != before) & kept)).size:
            problems.append(f"the image changed {changed.size} bytes outside of its outputs and its scratch memory, the first at "
                            f"{place_of(base + int(changed[0]), declared)}")
    else:
        problems.append(stopped(
            paths["cmod.log"].read_text(errors="replace"), paths["reached.bin"], requests,
            lambda word: ", ".join(map(str, follow(design, requests[:word]).busy.values())) or "nothing", late))
    if problems:
        paths["before.bin"].write_bytes(before.tobytes())
        _explain(destination, words, requests, [(one, found[one.index], goldens[one.index]) for one in outputs if found])
    else:
        for name in ("trace.bin", "final.bin", "reached.bin"):
            paths[name].unlink(missing_ok=True)
    summary = ". Note: ".join([*problems[:1], *schedule.notes[:1]]) if problems else "right"
    result = {"passed": not problems, "summary": summary, "cycles": None if problems else len(words), "timing_scope": TIMING_SCOPE,
              "problems": problems, "notes": schedule.notes, "runner_sha256": runner_sha256, "image_sha256": sha256_bytes(code),
              "words": len(words), "memory": {"address": base, "bytes": len(before)}, "command": argv}
    write_pretty_json(destination / "verification.json", result)
    return result


def _unwritten(buffer, written):
    """The first element of a wrong output that no layer writes."""
    starts = np.sort(buffer.places.ravel()) + buffer.address
    missing = layers.outside((starts, starts + buffer.stored.itemsize), layers.union(written)) if written else int(starts[0])
    if missing is None:
        return None
    offset = missing - buffer.address
    place = np.argwhere((buffer.places <= offset) & (offset < buffer.places + buffer.stored.itemsize))[0].tolist()
    return f"no layer writes the element {place} of output {buffer.index} at {missing:#x}"


def _explain(destination, words, requests, results):
    """Files for the author of a wrong image: its requests as text, and the found and expected outputs as arrays."""
    (destination / "requests.txt").write_text("".join(
        f"{number:6} {word:013x} {name} {' '.join(f'{field}={value}' for field, value in fields.items())}\n"
        for number, (word, (name, fields)) in enumerate(zip(words, requests))))
    for buffer, data, wanted in results:
        wanted = wanted[0] if isinstance(wanted, tuple) else wanted
        found, wanted = (np.frombuffer(one, buffer.dtype) if isinstance(one, bytes) else np.asarray(one) for one in (data, wanted))
        np.savez(destination / f"output{buffer.index}.npz", found=found.reshape(buffer.shape), expected=wanted.reshape(buffer.shape))
