"""Which layers of an NVDLA image run at the same time, and whether its result depends on how long they take.

The C model computes every layer exactly, but not how long it takes. So this reads the requests of an image and finds what would go
wrong on faster or slower hardware, such as a layer that reads the output of another one without a wait for it.
"""

from dataclasses import dataclass, field
import re

import numpy as np

ATOM = 8
CONVOLUTION = "CDMA", "CSC", "CMAC_A", "CMAC_B", "CACC"
BLOCKS = *CONVOLUTION, "SDP", "SDP_RDMA", "PDP", "PDP_RDMA"
DONE = {"SDP": "sdp_done_status", "PDP": "pdp_done_status"}


def ranges(starts, sizes):
    """Parts of memory as (first addresses, ends): sorted, and joined where they touch."""
    starts, sizes = np.broadcast_arrays(np.asarray(starts, np.int64).ravel(), sizes)
    order = np.argsort(starts)
    starts, ends = starts[order], np.maximum.accumulate((starts + sizes)[order])
    first = np.flatnonzero(np.append(True, starts[1:] > ends[:-1]))
    return starts[first], ends[np.append(first[1:], len(starts)) - 1]


def union(parts):
    return ranges(np.concatenate([first for first, _ in parts]), np.concatenate([end - first for first, end in parts]))


def shared(one, other):
    """The first address that two sets of ranges have in common, or None."""
    near = np.searchsorted(other[0], one[1]) - 1
    found = np.flatnonzero((near >= 0) & (other[1][near] > one[0]))
    return int(max(one[0][found[0]], other[0][near[found[0]]])) if found.size else None


def outside(one, other):
    """The first address of ``one`` that is not in ``other``, or None."""
    near = np.searchsorted(other[0], one[0], "right") - 1
    found = np.flatnonzero((near < 0) | (other[1][near] < one[1]))
    if not found.size:
        return None
    start, at = int(one[0][found[0]]), near[found[0]]
    return max(start, int(other[1][at])) if at >= 0 else start


def cube(address, line, surface, columns, lines, channels, *, bytes_each=1):
    """The memory of a cube: ``columns`` atoms of eight channels in each line."""
    starts = address + np.arange(-(-channels // ATOM))[:, None] * surface + np.arange(lines) * line
    return ranges(starts, columns * ATOM * bytes_each)


@dataclass(eq=False)
class Launch:
    """One block at work, with its settings at the launch."""
    block: str
    group: int
    word: int
    settings: dict
    reported: bool = False

    def __str__(self):
        return f"{self.block} (group {self.group}, launched by word {self.word})"

    def _cube(self, name, size="", **more):
        """A cube whose address and strides begin with ``name`` in the register file, and whose size begins with ``size``."""
        place = [self.settings[f"{name}_{part}"] for part in ("base_addr_low", "line_stride", "surface_stride")]
        return cube(*place, *(self.settings[size + axis] + 1 for axis in ("width", "height", "channel")), **more)

    def reads(self):
        """What the block reads from memory: [(what it is, its ranges)]"""
        have = self.settings
        if self.block == "CDMA":
            features = cube(have["datain_addr_low_0"], have["line_stride"], have["surf_stride"], have["datain_width"] + 1,
                            have["datain_height"] + 1, have["datain_channel"] + 1)
            return [("features", features), ("weights", ranges([have["weight_addr_low"]], have["weight_bytes"]))]
        if self.block == "PDP_RDMA":
            return [("its input", self._cube("src", "cube_in_"))]
        if self.block != "SDP_RDMA":
            return []
        found = [] if have["flying_mode"] else [("its input", self._cube("src"))]
        for stage, name in (("bs", "brdma"), ("bn", "nrdma")):
            if not have[f"{name}_disable"]:
                each = (1 + have[f"{name}_data_size"]) * (1 + (have[f"{name}_data_use"] == 2))
                found.append((f"the operand of {stage.upper()}", self._cube(stage, bytes_each=each) if have[f"{name}_data_mode"] else
                              ranges([have[f"{stage}_base_addr_low"]], (have["channel"] + 1) * each)))
        return found

    def writes(self):
        """The ranges that the block writes, or None."""
        if self.block == "PDP":
            return self._cube("dst", "cube_out_")
        return self._cube("dst") if self.block == "SDP" and not self.settings["output_dst"] else None

    def partners(self):
        """The other blocks of a layer whose last block is this one."""
        have = self.settings
        if self.block == "PDP":
            return ["PDP_RDMA"] if have["flying_mode"] else []
        operand = any(not have[f"{stage}_bypass"] and not have[f"{stage}_{part}_bypass"] and have[f"{stage}_{part}_src"]
                      for stage in ("bs", "bn") for part in ("alu", "mul"))
        return [*(CONVOLUTION if have["flying_mode"] else ()), *(["SDP_RDMA"] if operand or not have["flying_mode"] else [])]


@dataclass(eq=False)
class Layer:
    """The launches that compute one output together. ``done`` is the bit that says that the output is in memory."""
    launches: list
    done: str
    reads: list = field(default_factory=list)
    writes: tuple | None = None

    def __str__(self):
        return f"the {self.launches[0].block} layer launched by word {max(launch.word for launch in self.launches)}"


class Layers:
    """Follows the settings, launches and waits of an image. ``problems`` says what would go wrong with other timing.

    A block counts as busy from its launch until the image has waited for the done bit of its layer. ``writable`` has the ranges that the
    image may write, and ``written`` those that its layers write."""

    def __init__(self, design, writable):
        self.writable, self.written, self.problems = writable, [], []
        self.settings = {(block, group): dict(design.isa["csrs"][block.lower()]["reset"]) for block in BLOCKS for group in (0, 1)}
        self.producer, self.count = dict.fromkeys(BLOCKS, 0), dict.fromkeys(BLOCKS, 0)
        self.busy, self.unpaired, self.running, self.raised, self.flushed = {}, {block: [] for block in BLOCKS}, [], set(), False

    def step(self, word, name, fields):
        """One request of the image."""
        bits = [bit for bit, value in fields.items() if value]
        block, read, register = re.fullmatch(r"(\w+?)_(READ_)?((?:[DS]_|CFG_|STATUS)\w*)", name).groups()
        if name == "CDMA_READ_S_CBUF_FLUSH_STATUS":
            self.flushed |= bool(bits)
        elif name == "GLB_READ_S_INTR_STATUS":
            for bit in bits:
                self._wait(word, bit)
        elif name == "GLB_S_INTR_STATUS":
            for bit in bits:
                self._clear(word, bit)
        elif read or block not in BLOCKS:
            return
        elif register == "S_POINTER":
            self.producer[block] = fields["producer"]
        elif register.startswith("D_"):
            self._configure(word, name, block, register, fields)

    def _configure(self, word, name, block, register, fields):
        group = self.producer[block]
        launch = self.busy.get((block, group))
        if launch:
            if not launch.reported:
                layer = next((layer for layer in self.running if launch in layer.launches), None)
                self.problems.append(f"word {word} ({name}) writes to a register group that may still be at work: {launch}. "
                                     + (f"Wait for {layer.done} first" if layer else "Its layer is not complete yet"))
            launch.reported = True
        elif register != "D_OP_ENABLE":
            self.settings[block, group].update(fields)
        elif fields["op_en"]:
            self._launch(Launch(block, group, word, dict(self.settings[block, group])))

    def _launch(self, launch):
        block, turn = launch.block, self.count[launch.block] % 2
        if launch.group != turn:
            self.problems.append(f"word {launch.word} launches register group {launch.group} of {block}, but it is the turn of group {turn}")
        if block == "CDMA" and not self.flushed:
            self.problems.append(f"word {launch.word} launches CDMA without a wait for CDMA_READ_S_CBUF_FLUSH_STATUS.flush_done before")
        self.count[block] += 1
        self.busy[block, launch.group] = launch
        self.unpaired[block].append(launch)
        for last, bit in DONE.items():
            if self.unpaired[last] and not self._missing(self.unpaired[last][0]):
                blocks = [last, *self.unpaired[last][0].partners()]
                launches = [self.unpaired[one].pop(0) for one in blocks]
                self._start(Layer(launches, f"{bit}{launches[0].group}", [found for one in launches for found in one.reads()],
                                  launches[0].writes()))

    def _missing(self, launch):
        return [block for block in launch.partners() if not self.unpaired[block]]

    def _start(self, layer):
        """Compare what a complete layer reads and writes with the layers that may still run."""
        for other in self.running:
            clashes = [(f"reads {what}", where, "not have written", other.writes) for what, where in layer.reads]
            clashes += [("writes", layer.writes, "still write", other.writes)]
            clashes += [("writes", layer.writes, "still read", where) for _, where in other.reads]
            for does, mine, may, theirs in clashes:
                if mine and theirs and (address := shared(mine, theirs)) is not None:
                    self.problems.append(f"{layer} {does} at {address:#x}, which {other} may {may}. Wait for {other.done} before the launch")
                    break
        if layer.writes:
            if (address := outside(layer.writes, self.writable)) is not None:
                self.problems.append(f"{layer} writes at {address:#x}, outside of the outputs and the scratch memory")
            self.written.append(layer.writes)
        self.running.append(layer)

    def _wait(self, word, bit):
        block = next((block for block, name in DONE.items() if bit.startswith(name)), None)
        layer = next((layer for layer in self.running if layer.done == bit), None)
        if block is None:
            return
        if bit in self.raised:
            if layer:
                self.problems.append(f"word {word} waits for {bit} of {layer}, but the bit is still 1 from the layer before. Clear it with "
                                     "GLB_S_INTR_STATUS before the launch")
        elif layer:
            for one in [one for one in self.running[:self.running.index(layer) + 1] if one.launches[0].block == block]:
                self.running.remove(one)
                self.raised.add(one.done)
                for launch in one.launches:
                    del self.busy[launch.block, launch.group]
        elif launch := self.busy.get((block, int(bit[-1]))):
            self.problems.append(f"word {word} waits for {bit}, but the layer of {launch} still needs a launch of "
                                 f"{', '.join(self._missing(launch))}")
        else:
            self.problems.append(f"word {word} waits for {bit}, but no layer that sets it was launched")

    def _clear(self, word, bit):
        self.raised.discard(bit)
        if layer := next((layer for layer in self.running if layer.done == bit), None):
            self.problems.append(f"word {word} clears {bit}, which {layer} may already have set. The wait for it might never end")

    def end(self):
        """The image ends here."""
        for layer in self.running:
            self.problems.append(f"the image ends while {layer} may still run. Wait for {layer.done}")
        if left := [str(launch) for launches in self.unpaired.values() for launch in launches]:
            self.problems.append(f"launches without a complete layer: {', '.join(left)}")
