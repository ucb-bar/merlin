"""Expose exclusive SpadRequant path only. Bindings from Controller.scala:293-306,1491-1524."""

import re
from pathlib import Path


def ports(file, mod):
    porttext = (
        Path(file + ".sv")
        .read_text()
        .split("module " + mod + "(", 1)[1]
        .split(");", 1)[0]
        .strip()
    )
    result = {}
    for raw in porttext.splitlines():
        m = re.fullmatch(r"(?:(input|output)\s+(\[\d+:0\])?\s*)?(\w+),?", raw.strip())
        assert m, raw
        if m.group(1):
            direction = m.group(1)
            width = m.group(2) or ""
        result[m.group(3)] = (direction, width)
    return result


s = ports("SpadRequant128", "SpadRequant")
q = ports("MxRequantizer", "MxRequantizer")
external = {
    k: v for k, v in s.items() if k != "io_flush_busy" and not k.startswith("io_rq_")
}
external.update(
    {
        k: v
        for k, v in q.items()
        if k.startswith("io_scaleMem_write")
        or k
        in (
            "io_scale_flush_busy",
            "io_sr_tag_out",
            "io_lut2_write_valid",
            "io_lut2_write_ready",
        )
    }
)
external.update(
    {
        "sfout_outstanding": ("input", ""),
        "mx_lut_enabled": ("input", ""),
        "book0": ("input", "[95:0]"),
        "book1": ("input", "[95:0]"),
    }
)
for k in (
    "io_rq_in_ready",
    "io_rq_in_valid",
    "io_rq_in_bits",
    "io_rq_out_valid",
    "io_rq_out_ready",
    "io_rq_out_bits",
    "io_rq_out_garbage",
):
    external[k] = ("output", s[k][1])
wires = {
    "quant_input_ready": "",
    "quant_output_valid": "",
    "quant_output_bits": "[255:0]",
    "io_flush_busy": "",
}
pins = {k: k for k in q if k in external}
pins.update(
    {
        "io_mxacc_req_mx_data_in_valid": "io_active && io_rq_in_valid",
        "io_mxacc_req_mx_data_in_bits_fromDMA": "1'b1",
        "io_mxacc_req_mx_data_in_ready": "quant_input_ready",
        "io_mxacc_req_mx_data_out_ready": "io_active && io_rq_out_ready",
        "io_mxacc_req_mx_data_out_valid": "quant_output_valid",
        "io_mxacc_req_mx_data_out_bits_is_garbage": "io_rq_out_garbage",
        "io_mxacc_req_mx_mode": "io_fp4 ? (io_lut ? (io_lut_fp6 ? 2'd1 : 2'd0) : 2'd2) : 2'd0",
        "io_mxacc_req_mx_fp8_altfmt": "io_lut && io_lut_alt",
        "io_linear_scales": "io_active",
        "io_sr_tag_in": "io_active",
        "io_sr_lut_rows": "io_active && io_lut",
        "io_lut_en": "mx_lut_enabled || (io_active && io_lut)",
        "io_quant_lut_update_granularity": "{11'b0,io_lut_g}",
        "io_lut2_write_bits_entry_bits": "6'd6",
    }
)
for i in range(8):
    pins[f"io_mxacc_req_mx_data_in_bits_full_mx_data_in_{i}_0_bits"] = (
        f"io_rq_in_bits[{64 * i} +: 64]"
    )
for i in range(32):
    pins[f"io_mxacc_req_mx_data_out_bits_quant_mx_data_out_{i}_0_bits"] = (
        f"quant_output_bits[{8 * i} +: 8]"
    )
for i in range(64):
    pins[f"io_lut2_write_bits_data_{i}"] = "book1" if i % 2 else "book0"
assert not pins.keys() - q.keys()


def inst(mod, name, port, mp):
    conns = []
    for k, (d, w) in port.items():
        ref = mp.get(k, "'0" if d == "input" else "")
        conns.append(f"    .{k}({ref})")
    return f"  {mod} {name} (\n" + ",\n".join(conns) + "\n  );\n"


txt = (
    "module Chain(\n"
    + ",\n".join(f"  {d} {w} {k}" for k, (d, w) in external.items())
    + "\n);\n"
)
txt += "".join(f"  wire {w} {k};\n" for k, w in wires.items())
txt += """  assign io_flush_busy = io_scale_flush_busy || sfout_outstanding;
  assign io_rq_in_ready = io_active && quant_input_ready;
  assign io_rq_out_valid = io_active && quant_output_valid;
  assign io_rq_out_bits = quant_output_bits;
"""
txt += inst("SpadRequant", "sr", s, {k: k for k in s})
txt += inst("MxRequantizer", "rq", q, pins)
Path("Chain.sv").write_text(txt + "endmodule\n")
