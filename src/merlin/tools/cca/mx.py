"""Data dependencies of directly configured E4M3 scratchpad loops.

The binding supplies decoded operands, the current loop bank, DMA views and
checked memories. The controller protocol here is the one named by the
binding's profile and effect_sources. One node is one host-visible command.
A fence witnesses program order only. No issue or completion cycle is inferred.
"""

from merlin.tools.cca.comparison import _complete


class _Unresolved(Exception):
    pass


def _require(condition, reason):
    if not condition:
        raise _Unresolved(reason)


def _span(start, count, limit, unit, memory):
    end = start + count
    _require(0 <= start < end <= limit and start % unit == count % unit == 0,
             f"unaligned or out-of-bounds {memory} interval [{start}, {end}) with limit {limit}")
    return [start, end]


def _disjoint(a, b):
    return a[1] <= b[0] or b[1] <= a[0]


class _Graph:
    def __init__(self, lifted, profile):
        spec = lifted["target"]["spec"]
        cfg = profile["configuration"]
        native = cfg["native_projection"]
        self.dim = cfg["mesh_dim"]
        self.block = cfg["scale_block"]
        self.half = native["loop_storage"]["scale_elements_per_half"]
        scales = profile["storage_resources"]["scale_memory"]
        scratch, acc = (spec["local_memories"][key] for key in ("scratchpad", "accumulator"))
        self.depth = scratch["rows"]
        self.acc_rows = acc["rows"]
        fmt = profile["formats"]
        _require((self.dim, self.block, scratch["row_bytes"], acc["row_bytes"]) == (16, 32, 16, 128)
                 and fmt["operand"]["name"] == "fp8.e4m3.raw" and fmt["operand"]["bits"] == 8
                 and fmt["scale_byte"]["bits"] == 8 and fmt["bf16"]["bits"] == 16
                 and scales["bytes"] == 4 * self.half and scales["banks"] == 8
                 and scales["row_bytes"] == self.dim and "storage_resources.scale_memory.bytes" in profile["storage_sources"]
                 and native["scale_layouts"] == {"a": "[K/32][M]", "b": "[K/32][N]"},
                 "unsupported geometry, scale layout or numerical format")
        limits = profile["model_limits"]
        conflicts = [key for key, model in limits.items() if model["accumulator_rows"] != self.acc_rows]
        self.result = {
            "profile": profile["profile"],
            "scope": "declared storage dependencies on this path, assuming reset loop state and no hidden device calls",
            "capacity": {"scratchpad_rows": self.depth, "scale_half_bytes": self.half,
                         "accumulator_rows": self.acc_rows, "basis": "spec_and_rtl",
                         "model_limits": limits, "disagreeing_models": conflicts,
                         "storage_facts": [scratch["storage"], scales["rtl_fact"], acc["storage"]]},
            "launches": [], "lifetimes": [], "dependencies": [], "witnesses": [], "barriers": [],
        }
        self.words = {s["pc"]: s.get("word") for s in lifted["sites"]}
        self.operations = {op["event"]: op for op in lifted["hardware_loops"]}
        self.owners = {}
        self.scales = {}
        self.execute = {}
        self.scale_cfg = {}
        self.acc = None
        self.acc_base = 0
        self.fence = -1
        self.pending = None
        self.host_scales = None

    def write(self, memory, region, kind, **details):
        record = {"producer": self.seq, "pc": self.pc, "memory": memory, "kind": kind,
                  **region, **details, "last_use": None, "first_overwrite": None}
        self.result["lifetimes"].append(record)
        return record

    def replace(self, old):
        if old is not None and old["first_overwrite"] is None:
            _require(max(old["producer"], old["last_use"] or -1) < self.fence,
                     f"overwrite before full fence for {old['memory']} producer {old['producer']}")
            old["first_overwrite"] = self.seq

    def read(self, records, operand, **details):
        producers = []
        for record in records:
            _require(record is not None, f"missing {operand} producer")
            if record["last_use"] != self.seq:
                producers.append(record["producer"])
                record["last_use"] = self.seq
        self.result["dependencies"].append({"consumer": self.seq, "pc": self.pc, "operand": operand,
                                            "producers": producers, **details})

    def spad(self, first, count):
        return _span(first, count, self.depth, self.dim, "scratchpad rows")

    def publish(self, span, kind, **details):
        starts = range(*span, self.dim)
        for start in starts:
            self.replace(self.owners.get(start))
        record = self.write("scratchpad", {"rows": span}, kind, **details)
        for start in starts:
            self.owners[start] = record

    def consume(self, span, operand, *, kind=None):
        records = [self.owners.get(start) for start in range(*span, self.dim)]
        self.read(records, operand, scratchpad_rows=span)
        first = records[0]
        if kind is not None:
            _require(first["kind"] == kind and first["rows"] == span and all(r is first for r in records),
                     f"incomplete or overwritten {operand} from {kind}")
        return records

    def scale_write(self, role, half, count, kind, **details):
        _require(half in (0, 1), "invalid scale half")
        span = _span(0, count, self.half, self.dim, "scale bytes")
        self.replace(self.scales.get((role, half)))
        self.scales[role, half] = self.write("scale_memory", {"role": role, "half": half, "bytes": span},
                                            kind, **details)

    def load(self, event, fields):
        views = event["reads"]
        _require(not views.get("relative_to") and len(views.get("regions", ())) == 1,
                 views.get("unbounded", "unresolved DMA source"))
        view, = views["regions"]
        if event["name"] == "MX_LOAD_SCALES":
            _require(not fields["gated"] and fields["destination"] % self.half == 0
                     and fields["row_bytes"] == view["row_bytes"], "gated, partial or offset scale DMA")
            producer = None
            if self.host_scales is not None:
                seq, region = self.host_scales
                if seq < self.fence and views["ranges"] == [region] and view["bytes"] == region[1] - region[0]:
                    producer = seq
                    self.result["dependencies"].append({"consumer": self.seq, "pc": self.pc,
                                                        "operand": "host_scales", "producers": [seq],
                                                        "host_bytes": region})
            self.scale_write("B" if fields["select"] else "A", fields["destination"] // self.half,
                             view["bytes"], "scale_dma", host=view, reloaded_from=producer)
        else:
            _require((view["rows"], view["row_bytes"]) == (self.dim, self.dim)
                     and "copy" in event["effects"], "expected a complete unscaled code tile")
            config = event["effects"]["copy"]["configuration"]
            _require(config["shrunk"] == config["scale"] == 0, "transformed code DMA")
            self.publish(self.spad(fields["destination_row"], self.dim), "code_dma", host=view)

    def requant(self, event, span, m, n, resident_half):
        size = m * n // self.block
        host = event["memory"]
        _require(size % 32 == 0 and not host.get("relative_to") and len(host.get("ranges", ())) == 1,
                 "incomplete scale DMA words")
        (start, end), = host["ranges"]
        _require(start % 32 == 0 and end - start == size, "scale DMA footprint disagrees with group layout")
        self.host_scales = self.seq, [start, end]
        details = {"shape": [m, n], "layout": "tile_major", "scale_layout": "[N/32][M]",
                   "scale_host_bytes": [start, end], "scale_half": resident_half}
        self.publish(span, "requantized_codes", **details)
        if resident_half is not None:
            self.scale_write("A", resident_half, size, "requantized_scales", **details)

    def operand(self, role, span, outer, k, half):
        codes = self.consume(span, role + "_codes")
        scales = self.scales.get((role, half))
        size = outer * k // self.block
        _span(0, size, self.half, self.dim, "scale bytes")
        self.read([scales], role + "_scales", scale_half=half, scale_bytes=[0, size],
                  layout=f"[K/{self.block}][{'M' if role == 'A' else 'N'}]")
        _require(scales["bytes"] == [0, size] and scales["producer"] < self.fence,
                 f"{role} scale DMA needs a matching extent and full fence")
        if scales["kind"] == "requantized_scales" or any(c["kind"] == "requantized_codes" for c in codes):
            code = codes[0]
            reload = scales.get("reloaded_from") == code["producer"]
            _require(role == "A" and code["kind"] == "requantized_codes" and code["rows"] == span
                     and code["shape"] == [outer, k] and all(c is code for c in codes)
                     and (reload or scales["kind"] == "requantized_scales" and code["producer"] == scales["producer"]),
                     "codes and scales do not come from the same intact tiled requantization")
            self.result["witnesses"].append({
                "kind": "requant_scale_reload" if reload else "resident_requantization",
                **({"reload": scales["producer"], "host_bytes": code["scale_host_bytes"]} if reload else {}),
                "producer": code["producer"], "consumer": self.seq,
                "fence": code["producer"] + 1, "scratchpad_rows": span, "scale_half": half, "scale_bytes": size,
                "shape": [outer, k], "producer_pc": code["pc"], "consumer_pc": self.pc,
            })

    def launch(self, event, fields):
        loop = self.operations[self.seq]
        cfg, ex = self.scale_cfg, self.execute
        _require(loop["command"] == "LOOP_WS" and loop["flags"] == fields and loop["pc"] == self.pc
                 and loop["unrolls_to"]["PRELOAD_CMD"] and loop["reads"].get("ranges") == []
                 and fields["skip_stages"] == 7 and fields["spad_only"] == 1
                 and all(fields[key] == 0 for key in ("transpose_a", "transpose_b", "activation", "full_c", "resadd"))
                 and all(loop["addresses"][key] == 0 for key in ("A_lut", "B_lut", "A_scale", "B_scale")),
                 "expected a directly configured scratchpad product with no internal operand DMA")
        _require(ex.get("execute.ws") == 1
                 and all(ex["execute." + key] == 0 for key in ("lut", "alt_format", "weight_alt_xor", "a_format",
                                                               "b_format", "transpose_a", "transpose_b", "activation"))
                 and ex["execute.a_stride"] == ex["execute.c_stride"] == 1
                 and ex["execute.out_format"] in (0, 3), "expected direct E4M3 operands and a supported readout")
        shape = loop["shape"]
        i, j, k = (shape[key] for key in "IJK")
        _require(all(shape["pad_" + key] == 0 for key in "IJK") and i % 2 == j % 2 == k % 2 == 0
                 and [i, j, k] == [cfg.get(key) for key in "ijk"] and not cfg["managed"] and not cfg["act_in_place"],
                 "scale configuration must match unpadded complete groups")
        d = self.dim
        m, n, k = i * d, j * d, k * d
        a = self.spad(loop["addresses"]["A_spad"], m * k // d)
        b_size = k * n // d
        b = self.spad(loop["addresses"]["B_spad_end"] - b_size, b_size)
        bf16 = ex["execute.out_format"] == 3
        c = self.spad(fields["c_spad_row"], (2 if bf16 else 1) * m * n // d)
        _require(_disjoint(a, b) and _disjoint(c, a) and _disjoint(c, b), "overlapping A, B or C scratchpad rows")
        # Four 16x16 quadrants occupy each 16-row shared group (LoopMatmul.c_addr_shared).
        acc = _span(self.acc_base, i // 2 * (j // 2) * d, self.acc_rows, d, "accumulator rows")
        if fields["inc_acc_address"]:
            _require(acc[1] - acc[0] <= self.acc_rows // 2, "alternating accumulator spans exceed one half")
        self.operand("A", a, m, k, cfg["act_half"])
        self.operand("B", b, n, k, cfg["weight_half"])
        if fields["accumulate"]:
            _require(self.acc and self.acc["rows"] == acc and self.acc["shape"] == [m, n],
                     "accumulate needs a live accumulator of the same shape and placement")
            self.read([self.acc], "accumulator_seed", accumulator_rows=acc)
            self.result["witnesses"].append({
                "kind": "split_k_accumulation", "producer": self.acc["producer"], "consumer": self.seq,
                "producer_pc": self.acc["pc"], "consumer_pc": self.pc, "accumulator_rows": acc,
                "fence": self.acc["producer"] + 1,
            })
        if self.acc is not None:
            self.acc["first_overwrite"] = self.seq
        self.acc = self.write("accumulator", {"rows": acc}, "shared_quadrants", shape=[m, n])
        if fields["inc_acc_address"]:
            self.acc_base = (self.acc_base + self.acc_rows // 2) % self.acc_rows
        if bf16:
            self.publish(c, "bf16", shape=[m, n])
        else:
            _require(fields["reuse_tiled"] == 1, "expected tiled requantized output")
            self.requant(event, c, m, n, 1 - cfg["act_half"] if cfg["resident"] else None)
        self.result["launches"].append({
            "event": self.seq, "pc": self.pc, "slot": loop["slot"], "m": m, "n": n, "k": k,
            "encoding": "E4M3", "output": "BF16" if bf16 else "tiled E4M3", "scale": "E8M0",
            "scratchpad_rows": {"A": a, "B": b, "C": c}, "accumulator_rows": acc,
            "scale_halves": {"A": cfg["act_half"], "B": cfg["weight_half"]},
        })

    def process(self, event):
        name, f = event["name"], event["fields"]
        _require(None not in f.values(), f"unknown {name} operand")
        if self.host_scales is not None:
            _, region = self.host_scales
            memory = event.get("memory", {})
            if (any("range" not in w or not _disjoint(w["range"], region)
                    for w in event.get("host_writes_since_previous", ())) or memory.get("unbounded")
                    or memory.get("relative_to") or any(not _disjoint(w, region) for w in memory.get("ranges", ()))):
                self.host_scales = None
        if name == "fence":
            _require(self.words[self.pc] == "0x0ff0000f", "expected a full RISC-V fence")
            self.fence = self.seq
            self.pending = None
            return
        _require(self.pending is None, f"missing full fence after event {self.pending}")
        if name == "CONFIG_CMD":
            if event["form"] == "execute":
                _require(f["execute.strides_only"] == 0, "partial execute configuration")
                self.execute = f
            else:
                _require(event["form"] in ("load", "store"), "unsupported configuration")
        elif name == "CONFIG_SCALE_MEM":
            self.scale_cfg = f
        elif name in ("LOOP_WS_CONFIG_SPAD_AB", "LOOP_WS_CONFIG_BOUNDS") or (name == "FLUSH_CMD" and self.seq == 0):
            pass  # the lifter associates each configuring instruction with its actual launch bank
        elif name in ("LOAD_CMD", "MX_LOAD_SCALES"):
            self.load(event, f)
        elif name == "STORE_CMD":
            _require("unknown" not in event["effects"] and f["source_columns"] == self.dim
                     and event["memory"].get("ranges"), "incomplete scratchpad readout")
            self.consume(self.spad(f["source_row"], f["source_rows"]), "host_readout")
        elif name == "LOOP_WS":
            self.launch(event, f)
            self.pending = self.seq
        elif name in ("VPU_EXEC", "SPAD_REQUANT"):
            effects = event["effects"]
            _require("unknown" not in effects, effects.get("unknown"))
            src, dst = (effects[key][0]["rows"] for key in ("local_reads", "local_writes"))
            for first, end in (src, dst):
                self.spad(first, end - first)
            if name == "VPU_EXEC":
                _require(f["op"] in (3, 4) and src == dst and not f["broadcast"], "unsupported VPU operation")
                # The in-place read and write are one command. Check earlier
                # users before this read becomes the old value's last use.
                self.replace(self.owners.get(src[0]))
            records = self.consume(src, "bf16", kind="bf16")
            shape = records[0]["shape"]
            if name == "VPU_EXEC":
                self.publish(dst, "bf16", shape=shape, op=f["op"], immediate=f["immediate"])
            else:
                _require(f["tiled"] and shape == [f["m"], f["n"]] and _disjoint(src, dst),
                         "expected tiled E4M3 with matching BF16 input and disjoint output")
                self.requant(event, dst, *shape, 0 if f["resident"] else None)
            self.pending = self.seq
        else:
            raise _Unresolved(f"unsupported command {name}")


def analyze_mx(lifted):
    """Return bounded accelerator dependencies only for the selected controller protocol."""
    spec = lifted["target"].get("spec") or {}
    profile = spec.get("dataflow", {})
    if profile.get("profile") != "mx.e4m3_spad.v1":
        return None
    event = {}
    graph = None
    try:
        graph = _Graph(lifted, profile)
        for seq, event in enumerate(lifted["events"]):
            _require(event["seq"] == seq, "missing command occurrence")
            graph.seq, graph.pc = seq, event["pc"]
            graph.process(event)
        _require(graph.pending is None, f"missing full fence after event {graph.pending}")
        _require(_complete(lifted) and not lifted["status"].get("truncated")
                 and len(lifted["events"]) == lifted["status"]["commands"], "incomplete command path")
    except (_Unresolved, KeyError, IndexError, TypeError) as error:
        result = graph.result if graph else {"profile": profile["profile"], "barriers": []}
        result["barriers"].append({"event": event.get("seq"), "pc": event.get("pc"), "reason": str(error)})
        result["witnesses"] = []
        result["coverage"] = "prefix_only"
        return result
    return graph.result | {"coverage": "declared_path"}
