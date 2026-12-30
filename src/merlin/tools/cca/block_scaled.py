"""Issue-order dependencies for banked block-scaled products.

The ISA binding maps decoded fields onto transfers, packed accumulator groups
and scale banks. No trace, model cycle counts or target identifiers are inputs.
"""

from .comparison import _complete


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
        self.protocol = profile["protocol"]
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
        self.pack = self.protocol["accumulator_group"]
        self.word = self.protocol["dma_alignment"]
        self.operand_format = fmt["operand"]["name"]
        _require(self.dim > 0 and self.block > 0 and self.pack > 0 and self.word > 0
                 and self.block % self.dim == 0 and self.dim == scratch["row_bytes"]
                 and acc["row_bytes"] * 8 == self.dim * self.protocol["accumulator_bits"]
                 and self.operand_format == self.protocol["format"] and fmt["operand"]["bits"] == 8
                 and fmt["scale_byte"]["bits"] == 8 and fmt["bf16"]["bits"] == 16
                 and scales["bytes"] == 4 * self.half and scales["row_bytes"] == self.dim
                 and "storage_resources.scale_memory.bytes" in profile["storage_sources"]
                 and native["scale_layouts"] == {"a": f"[K/{self.block}][M]", "b": f"[K/{self.block}][N]"},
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
        if self.action == "scales":
            _require(not fields["gated"] and fields["destination"] % self.half == 0
                     and fields["width"] == view["row_bytes"], "gated, partial or offset scale DMA")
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
            self.publish(self.spad(fields["base"], self.dim), "code_dma", host=view)

    def requant(self, event, span, m, n, resident_half):
        size = m * n // self.block
        host = event["memory"]
        _require(size % self.word == 0 and not host.get("relative_to") and len(host.get("ranges", ())) == 1,
                 "incomplete scale DMA words")
        (start, end), = host["ranges"]
        _require(start % self.word == 0 and end - start == size, "scale DMA footprint disagrees with group layout")
        self.host_scales = self.seq, [start, end]
        details = {"shape": [m, n], "layout": "tile_major", "scale_layout": f"[N/{self.block}][M]",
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
        _require(loop["command"] == event["name"] and loop["flags"] == event["fields"]
                 and loop["pc"] == self.pc and loop["unrolls_to"][self.protocol["product_stage"]]
                 and loop["reads"].get("ranges") == []
                 and all(loop["addresses"][key] == 0 for key in self.protocol["unused_addresses"]),
                 "expected a directly configured scratchpad product with no internal operand DMA")
        _require(ex and str(ex["output"]) in self.protocol["outputs"], "unsupported configured readout")
        shape = loop["shape"]
        i, j, k = (shape[key] for key in "IJK")
        _require(all(shape["pad_" + key] == 0 for key in "IJK") and i % self.pack == j % self.pack == 0
                 and k * self.dim % self.block == 0
                 and [i, j, k] == [cfg.get(key) for key in "ijk"],
                 "scale configuration must match unpadded complete groups")
        d = self.dim
        m, n, k = i * d, j * d, k * d
        a = self.spad(loop["addresses"][self.protocol["left_base"]], m * k // d)
        b_size = k * n // d
        b = self.spad(loop["addresses"][self.protocol["right_end"]] - b_size, b_size)
        output = self.protocol["outputs"][str(ex["output"])]
        _require(output in ("BF16", "tiled " + self.protocol["encoding"]), "unsupported output encoding")
        bf16 = output == "BF16"
        c = self.spad(fields["destination"], (2 if bf16 else 1) * m * n // d)
        _require(_disjoint(a, b) and _disjoint(c, a) and _disjoint(c, b), "overlapping A, B or C scratchpad rows")
        acc = _span(self.acc_base, i // self.pack * (j // self.pack) * d, self.acc_rows, d, "accumulator rows")
        if fields["advance"]:
            _require(acc[1] - acc[0] <= self.acc_rows // 2, "alternating accumulator spans exceed one half")
        self.operand("A", a, m, k, cfg["left"])
        self.operand("B", b, n, k, cfg["right"])
        if "planes" in self.protocol:
            planes = loop.get("planes", {})
            status = planes.get("status", "missing")
            _require(status in ("matched", "requires_reset") and len(planes.get("reads", ())) == 2,
                     f"unverified scale layout at issue ({status})")
            for record, role, bank in zip(planes["reads"], ("A", "B"), (cfg["left"], cfg["right"]), strict=True):
                current = self.scales[role, bank]
                _require(record["bank"] == bank and [p["step"] for p in record["producers"]] == [current["producer"]],
                         f"{role} scale producer disagrees with the issue trace")
            if status == "requires_reset":
                self.result.setdefault("conditions", []).append({
                    "event": self.seq, "pc": self.pc, "reason": "scale write before explicit layout configuration",
                    "reads": planes["reads"],
                })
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
        self.acc = self.write("accumulator", {"rows": acc}, "packed_tiles", shape=[m, n])
        if fields["advance"]:
            self.acc_base = (self.acc_base + self.acc_rows // 2) % self.acc_rows
        if bf16:
            self.publish(c, "bf16", shape=[m, n])
        else:
            _require(fields["tiled"] == 1, "expected tiled requantized output")
            self.requant(event, c, m, n, 1 - cfg["left"] if cfg["resident"] else None)
        self.result["launches"].append({
            "event": self.seq, "pc": self.pc, "slot": loop["slot"], "m": m, "n": n, "k": k,
            "encoding": self.protocol["encoding"], "output": output, "scale": self.protocol["scale_encoding"],
            "scratchpad_rows": {"A": a, "B": b, "C": c}, "accumulator_rows": acc,
            "scale_halves": {"A": cfg["left"], "B": cfg["right"]},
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
        rule = self.protocol["commands"].get(name)
        _require(rule is not None, f"unsupported command {name}")
        if "forms" in rule:
            rule = rule["forms"][event["form"]]
        self.action = rule["action"]
        _require(all(f[key] in allowed for key, allowed in rule.get("requires", {}).items()),
                 f"unsupported {name} configuration")
        f = {key: f[field] for key, field in rule.get("fields", {}).items()}
        if self.action == "configure":
            self.execute = f
        elif self.action == "select":
            self.scale_cfg = f
        elif self.action == "configuration" or (self.action == "reset" and self.seq == 0):
            pass
        elif self.action in ("codes", "scales"):
            self.load(event, f)
        elif self.action == "readout":
            _require("unknown" not in event["effects"] and f["width"] == self.dim
                     and event["memory"].get("ranges"), "incomplete scratchpad readout")
            self.consume(self.spad(f["base"], f["rows"]), "host_readout")
        elif self.action == "product":
            self.launch(event, f)
            self.pending = self.seq
        elif self.action in ("pointwise", "requantize"):
            effects = event["effects"]
            _require("unknown" not in effects, effects.get("unknown"))
            _require(len(effects["local_reads"]) == len(effects["local_writes"]) == 1,
                     "resident reuse requires contiguous code rows")
            src, dst = (effects[key][0]["rows"] for key in ("local_reads", "local_writes"))
            for first, end in (src, dst):
                self.spad(first, end - first)
            if self.action == "pointwise":
                _require(src == dst, "unsupported VPU operation")
                # The in-place read and write are one command. Check earlier
                # users before this read becomes the old value's last use.
                self.replace(self.owners.get(src[0]))
            records = self.consume(src, "bf16", kind="bf16")
            shape = records[0]["shape"]
            if self.action == "pointwise":
                self.publish(dst, "bf16", shape=shape, op=f["op"], immediate=f["immediate"])
            else:
                _require(f["tiled"] and shape == [f["m"], f["n"]] and _disjoint(src, dst),
                         "expected tiled codes with matching BF16 input and disjoint output")
                self.requant(event, dst, *shape, 0 if f["resident"] else None)
            self.pending = self.seq
        else:
            raise _Unresolved(f"unsupported command {name}")


def analyze(lifted):
    """Return bounded accelerator dependencies only for the selected controller protocol."""
    spec = lifted["target"].get("spec") or {}
    profile = spec.get("dataflow", {})
    if not profile.get("protocol"):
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
    coverage = "conditional_on_reset" if graph.result.get("conditions") else "declared_path"
    return graph.result | {"coverage": coverage}


def formats(spec, result):
    """Resolve the operand family only after the direct launch graph checked its config."""
    sem = spec.get("semantics", {})
    df = spec.get("dataflow", {})
    graph = result.get("block_scaled", {})
    if not df.get("protocol") or graph.get("coverage") != "declared_path":
        return {}
    forms = [
        f
        for f in sem.get("projection_formats", ())
        if f["config_code"] == df["protocol"]["config_code"]
        and df["configuration"]["mesh_dim"] in f["decoder_meshes"]
        and not f["codebook_entries"]
    ]
    if len(forms) != 1 or forms[0]["operand"]["name"] != df["protocol"]["format"]:
        return {}
    return {r["event"]: (forms[0]["name"], r["output"], forms[0]["operand"]["name"]) for r in graph["launches"] if r["encoding"] == df["protocol"]["encoding"]}


def compare(a, b, hints):
    if any((arm.get("block_scaled") or {}).get("coverage") == "conditional_on_reset" for arm in (a, b)):
        return
    if a.get("block_scaled") and b.get("block_scaled"):
        for reload in a["block_scaled"].get("witnesses", ()):
            if reload["kind"] != "requant_scale_reload":
                continue
            retained = next((w for w in b["block_scaled"].get("witnesses", ()) if w["kind"] == "resident_requantization"
                             and w["shape"] == reload["shape"] and w["scale_bytes"] == reload["scale_bytes"]), None)
            if retained:
                hints.append({"family": "resident_requantization", "relation": "scale_reload",
                              "candidate": reload, "expert": retained, "candidate_loads": [reload["reload"]],
                              "expert_loads": [], "status": "hypothesis",
                              "requires": ["check shape, scale layout, half ownership and code lifetimes",
                                           "verify the full fence, observable outputs and matched execution"]})
                break
