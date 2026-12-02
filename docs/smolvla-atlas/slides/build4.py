"""10-slide model-mapping section. FireSim = taped-out SoC configuration only. Every chart says where its numbers come from."""

import json as _json
import os as _os

exec(open(__file__.replace("build4.py", "helpers.py")).read())

_box, _arrow, _chart = box, arrow, chart


def chart(*a, **k):
    if not k.get("log") and k.get("minv") is None and a[1] not in (XL_CHART_TYPE.LINE_MARKERS,):
        k["minv"] = 0
    return _chart(*a, **k)


def _nostyle(shape):
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


def box(*a, **k):
    b = _box(*a, **k)
    _nostyle(b)
    if k.get("line") is None:
        b.line.fill.background()
    return b


def arrow(*a, **k):
    c = _arrow(*a, **k)
    _nostyle(c)
    return c


def color_points(ch, colors):
    ser = ch.plots[0].series[0]
    for i, col in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col


def white_labels(ch, series=0, fmt="0.0"):
    dl = ch.plots[0].series[series].data_labels
    dl.show_value = True
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.font.color.rgb = WHITE
    dl.font.size = Pt(8)


GREEN = RGBColor(0x2E, 0x8B, 0x57)
NPU, FS, SI, AN = "[Measured: npu_model]", "[Measured: FireSim, taped-out SoC]", "[Measured: silicon]", "[Analytical]"
R = _json.load(open(_os.environ["RESULTS_JSON"])) if _os.environ.get("RESULTS_JSON") else {}

# ============================================================ 1. status
s = setup("SmolVLA on Atlas: Status")
stages = [
    ("Vision encoder", "SigLIP, 12 layers", "1024 tokens, 86 MB FP8"),
    ("Language prefix", "SmolLM2, 16 layers", "113 tokens, 157 MB FP8"),
    ("Action expert x10", "16 layers per flow step", "50 tokens, 98 MB FP8"),
    ("Decode", "state to actions", "50 x 6 actions"),
]
cw, gx, x0 = 1.85, 0.12, 2.05
for i, (h, a, b) in enumerate(stages):
    x = x0 + i * (cw + gx)
    box(
        s,
        x,
        1.35,
        cw,
        0.8,
        [
            (h, {"bold": True, "size": 10.5, "color": WHITE}),
            (a, {"size": 8.5, "color": WHITE}),
            (b, {"size": 8.5, "color": WHITE}),
        ],
        fill=NAVY,
        name=f"Stage {h}",
    )
    if i < 3:
        arrow(s, x + cw + 0.005, 1.75, x + cw + gx - 0.005, 1.75, color=GRAY, width=1)
fs_flow = R.get("fs_flow_cell", "step 0 exact; steps 1-9 running")
grid = {
    "npu_model": [
        ("compiled; full run in progress", "run"),
        ("compiled; full run in progress", "run"),
        ("exact, all 10 steps", "done"),
        ("exact", "done"),
    ],
    "FireSim\n(taped-out SoC)": [
        ("q_proj kernel exact", "run"),
        ("not yet", "no"),
        (fs_flow, "done"),
        ("exact", "done"),
    ],
    "Silicon board": [
        ("layer 0 packaged", "run"),
        ("layer 0 packaged", "run"),
        ("MLP tile cycle-exact", "done"),
        ("n/a", "no"),
    ],
}
fills = {"done": (RGBColor(0xD9, 0xF0, 0xE3), GREEN), "run": (WARM, RGBColor(0x9A, 0x6B, 0x00)), "no": (LGRAY, GRAY)}
for r, (plat, cells) in enumerate(grid.items()):
    y = 2.3 + r * 0.5
    tx(s, 0.5, y, 1.5, 0.42, [[(plat, {"bold": True, "size": 9.5, "color": NAVY})]], anchor=MSO_ANCHOR.MIDDLE)
    for i, (t, st) in enumerate(cells):
        f, c = fills[st]
        box(
            s,
            x0 + i * (cw + gx),
            y,
            cw,
            0.42,
            [(t, {"size": 8.5, "bold": False, "color": c})],
            fill=f,
            name=f"Cell {r} {i}",
        )
box(s, 0.5, 3.95, 9.0, 0.95, [], fill=TINT, name="E2E band")
tx(
    s,
    0.65,
    4.0,
    8.7,
    0.9,
    [
        {
            "runs": [
                ("Full inference: ", {"bold": True, "size": 10, "color": NAVY}),
                (
                    "every op compiles to Atlas (2,136 + 1,284 + 1 regions, 0 host fallbacks). npu_model is running prefix -> 10 flow steps -> decode; "
                    "FireSim runs each stage on the taped-out SoC, bit-exact against npu_model, and sums the stage times.",
                    {"size": 9.5},
                ),
            ],
            "space": 3,
        },
        {
            "runs": [
                (
                    "green = bit-exact result, gold = compiled or partial, gray = not started",
                    {"size": 8.5, "color": GRAY},
                )
            ]
        },
    ],
)

# ============================================================ 2. what is measured where
s = setup("What Is Measured Where")
rows = [
    ("Cycles per launch", "y", "y", "y"),
    ("Retired instructions", "y", "y", "y"),
    ("MXU / VPU busy counters", "m", "y", "n"),
    ("DMA bytes", "y", "y", "n"),
    ("Real DRAM path", "n", "y", "n"),
    ("Host time (copies, conversion)", "n", "y", "n"),
]
cols = ["npu_model", "FireSim\ntaped-out SoC", "Silicon"]
for j, c in enumerate(cols):
    box(
        s,
        3.0 + j * 1.05,
        1.3,
        1.0,
        0.5,
        [(c, {"bold": True, "size": 8.5, "color": WHITE})],
        fill=NAVY,
        shape=MSO_SHAPE.RECTANGLE,
        name=f"Col {j}",
    )
for i, (lab, *vals) in enumerate(rows):
    y = 1.85 + i * 0.4
    box(
        s,
        0.5,
        y,
        2.45,
        0.36,
        [(lab, {"size": 9, "bold": False, "color": NAVY})],
        fill=TINT if i % 2 == 0 else WHITE,
        shape=MSO_SHAPE.RECTANGLE,
        align=PP_ALIGN.LEFT,
        name=f"Row {i}",
    )
    for j, v in enumerate(vals):
        sym, col = {"y": ("●", GREEN), "m": ("◐", GOLD), "n": ("○", MGRAY)}[v]
        box(
            s,
            3.0 + j * 1.05,
            y,
            1.0,
            0.36,
            [(sym, {"size": 11, "bold": False, "color": col})],
            fill=TINT if i % 2 == 0 else WHITE,
            shape=MSO_SHAPE.RECTANGLE,
            name=f"Cell {i} {j}",
        )
tx(
    s,
    0.5,
    4.3,
    5.6,
    0.8,
    [
        [
            (
                "◐ npu_model also counts operand push/pop as busy. Memory: npu_model's default curve (ee290sim_vcs_probe.json) is DDR3 behind a 64-bit AXI port, "
                "measured in VCS (~46-cycle latency, ~1.4 B/cycle). The taped-out SoC reaches DRAM over a 32-bit serial link: 0.51-0.53 B/cycle.",
                {"size": 8.5, "color": GRAY},
            )
        ]
    ],
)
box(s, 6.35, 1.3, 3.15, 3.8, [], fill=TINT, shape=MSO_SHAPE.RECTANGLE, name="Defs")
tx(
    s,
    6.5,
    1.38,
    2.9,
    3.7,
    [
        {"runs": [("Useful MXU", {"bold": True, "size": 9.5, "color": NAVY})], "space": 0},
        {
            "runs": [
                (
                    "valid MACs of the layer shape / (1024 x measured cycles), per MXU. Needs only cycles, so it exists on every platform.",
                    {"size": 8.5},
                )
            ],
            "space": 5,
        },
        {"runs": [("Busy", {"bold": True, "size": 9.5, "color": NAVY})], "space": 0},
        {
            "runs": [
                (
                    "cycles a unit's activity counter is on, incl. pipeline fill, padding rows and weight pushes. Explains gaps; never reported as utilization.",
                    {"size": 8.5},
                )
            ],
            "space": 5,
        },
        {"runs": [("FireSim, taped-out SoC", {"bold": True, "size": 9.5, "color": NAVY})], "space": 0},
        {
            "runs": [
                (
                    "RTL of the taped-out SoC + bringup FPGA; DRAM over the 32-bit serial link (simulated at 500 MHz; the real link may be slower).",
                    {"size": 8.5},
                )
            ],
            "space": 5,
        },
        {"runs": [("Silicon", {"bold": True, "size": 9.5, "color": NAVY})], "space": 0},
        {
            "runs": [
                (
                    "the taped-out chip on the board, no DRAM: cycles and instructions, compared exactly with npu_model.",
                    {"size": 8.5},
                )
            ],
            "space": 5,
        },
        {
            "runs": [
                ("Tags: ", {"bold": True, "size": 8.5, "color": NAVY}),
                ("[Measured: platform] = from runs. [Analytical] = from model shapes.", {"size": 8.5}),
            ]
        },
    ],
)

# ============================================================ 3. analytical bounds
s = setup("What the Taped-Out Memory System Allows")
chart(
    s,
    XL_CHART_TYPE.COLUMN_CLUSTERED,
    0.5,
    1.3,
    4.5,
    3.0,
    ["Vision layer", "Language layer", "Action-expert layer"],
    [("FP8 weights", (7.1, 9.8, 6.1)), ("Peak activations", (9.0, 1.6, 0.65)), ("VMEM", (1.05, 1.05, 1.05))],
    [NAVY, GOLD, MGRAY],
    title=f"{AN} One layer vs 1 MiB VMEM (MB)",
    numfmt="0.0#",
    gap=60,
    name="VMEM fit chart",
    size=8.5,
)
chart(
    s,
    XL_CHART_TYPE.BAR_CLUSTERED,
    5.2,
    1.3,
    4.3,
    3.0,
    ["Vision encoder\n1,250 MAC/byte", "Language prefix\n115 MAC/byte", "Action flow step\n50 MAC/byte"],
    [("Max useful MXU", (65, 6.0, 2.7))],
    [MBLUE],
    title=f"{AN} Max useful MXU at 0.53 B/cycle (%)",
    legend=False,
    numfmt="0.0",
    reverse=True,
    maxv=100,
    name="Roofline chart",
    size=8.5,
)
tx(
    s,
    0.5,
    4.4,
    9.0,
    0.8,
    [
        {
            "runs": [
                ("Weights never fit: ", {"bold": True, "size": 9.5, "color": NAVY}),
                (
                    "353 MB of FP8 weights stream from DRAM every pass. One MXU needs 1,932 MACs per byte at 0.53 B/cycle; a flow step has 50. "
                    "Floors: 185M cycles per flow step, 2.3G for full inference (4.6 s at 500 MHz). ",
                    {"size": 9.5},
                ),
                ("Activations fit ", {"bold": True, "size": 9.5, "color": NAVY}),
                (
                    "for flow and language layers: keeping them in VMEM cuts a step's DMA from 493 MB (npu_model) to ~100 MB.",
                    {"size": 9.5},
                ),
            ]
        }
    ],
)

# ============================================================ 4. kernel transformations
s = setup("Kernel Transformations")
cols3 = [
    (
        "1. Weight reuse",
        ["Keep 512 input rows in VMEM and", "load each weight column once for", "all of them, not once per 32 rows."],
    ),
    ("2. Prefetch weights", ["Load the next weight column", "while the MXU multiplies", "the current one."]),
    (
        "3. Fuse elementwise ops",
        ["Several elementwise ops and FP8", "conversions run as one VPU program;", "values stay in registers."],
    ),
]
for i, (h, lines) in enumerate(cols3):
    x = 0.5 + i * 3.05
    box(
        s,
        x,
        1.3,
        2.9,
        0.34,
        [(h, {"bold": True, "size": 10, "color": WHITE})],
        fill=NAVY,
        shape=MSO_SHAPE.RECTANGLE,
        name=f"KT {i}",
    )
    box(
        s,
        x,
        1.66,
        2.9,
        0.72,
        [(l, {"size": 8.5, "bold": False}) for l in lines],
        fill=TINT,
        shape=MSO_SHAPE.RECTANGLE,
        name=f"KT {i} how",
    )
chart(
    s,
    XL_CHART_TYPE.COLUMN_CLUSTERED,
    0.5,
    2.5,
    2.9,
    2.7,
    ["Naive loop", "Reuse inputs", "Weight reuse x16"],
    [("MB", (42.5, 24.4, 3.5))],
    [NAVY],
    title=f"{NPU}\nvision q_proj DMA traffic (MB)",
    legend=False,
    numfmt="0.0",
    name="KT1 chart",
    size=8,
)
st = R.get("fs_stream")  # FireSim taped-out SoC 16-row before/after streaming (M cycles)
if st:
    chart(
        s,
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        3.55,
        2.5,
        2.9,
        2.7,
        ["npu_model (DDR3)", "FireSim (serial link)"],
        [("Without prefetch", (3.08, st[0])), ("With prefetch", (2.61, st[1]))],
        [LBLUE, NAVY],
        title="[Measured] vision q_proj (M cycles)",
        numfmt="0.00",
        name="KT2 chart",
        size=8,
    )
else:
    chart(
        s,
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        3.55,
        2.5,
        2.9,
        2.7,
        ["16-row blocks"],
        [("Before", (3.08,)), ("After", (2.61,))],
        [LBLUE, NAVY],
        title=f"{NPU}\nvision q_proj (M cycles)",
        numfmt="0.00",
        name="KT2 chart",
        size=8,
    )
chart(
    s,
    XL_CHART_TYPE.BAR_CLUSTERED,
    6.6,
    2.5,
    2.9,
    2.7,
    ["RMSNorm + 3 FP8 casts", "multiply + 3 FP8 casts", "RoPE"],
    [("Unfused", (1.95, 1.74, 0.34)), ("Fused", (0.33, 0.26, 0.20))],
    [LBLUE, NAVY],
    title=f"{NPU}\ncycles per group (M)",
    numfmt="0.00",
    reverse=True,
    gap=40,
    name="KT3 chart",
    size=8,
)

# ============================================================ 5. graph passes
exec(open(__file__.replace("build4.py", "graphpass.py")).read())
s.shapes.title.text_frame.paragraphs[0].runs[0].text = "Graph Transformations"

# ============================================================ 6. q_proj on both platforms
s = setup("Vision q_proj Kernel: npu_model vs FireSim")
p11 = R.get("fs_p11_useful")
chart(
    s,
    XL_CHART_TYPE.COLUMN_CLUSTERED,
    0.5,
    1.3,
    5.0,
    3.2,
    ["Naive loop", "Reuse inputs", "Scales set once", "Weight reuse x16", "+ store as produced", "+ prefetch weights"],
    [
        ("npu_model, DDR3 curve", (1.8, 3.1, 3.6, 13.7, 19.1, 22.6)),
        ("FireSim, taped-out SoC", (0.70, 1.21, 1.39, 6.91, 8.5, p11)),
    ],
    [LBLUE, NAVY],
    title="[Measured] useful MXU1, 1024x768x768 (%)",
    numfmt="0.0",
    maxv=30,
    name="QP ladder",
    size=8.5,
)
dec = R.get("fs_p11_cycles")
cats = [
    "Floor: all MACs at 1024/cycle (0.59)",
    "Floor: 3.55 MB at 0.53 B/cycle",
    "Measured: weight reuse + store as produced (6.94)",
]
ser = [("MAC cycles", (0.59, None, 0.59)), ("DMA floor", (None, 6.70, None)), ("MXU waiting", (None, None, 6.35))]
if dec:
    cats.append(f"Measured: + prefetch weights ({dec:.2f})")
    ser = [(n, v + ((0.59,) if n == "MAC cycles" else (None,) if n == "DMA floor" else (dec - 0.59,))) for n, v in ser]
qd = chart(
    s,
    XL_CHART_TYPE.BAR_STACKED,
    5.7,
    1.3,
    3.8,
    3.2,
    cats,
    ser,
    [NAVY, LBLUE, LGRAY],
    title="[Analytical floors + measured FireSim] M cycles",
    numfmt="0.00",
    reverse=True,
    gap=45,
    label_pos=XL_LABEL_POSITION.CENTER,
    name="QP decomposition",
    size=8,
)
qd.plots[0].series[0].data_labels.show_value = False
note(
    s,
    4.6,
    "Why the platforms differ: the memory system. ",
    "Without DRAM, npu_model, FireSim and silicon agree cycle for cycle. npu_model's default memory curve is DDR3 on a 64-bit AXI port (~1.4 B/cycle); "
    "the taped-out SoC moves 0.53 B/cycle over its serial link, so npu_model shows 2.6x higher utilization. On FireSim this kernel runs at 98% of its DMA floor, so prefetching gains only 1.7% there: only fewer bytes help.",
    h=0.6,
    size=9,
)

# ============================================================ 7. highest utilization reached
s = setup("Highest Utilization Reached (Compute Only): 45.6% MXU")
for i, (big, lab, sub) in enumerate(
    [
        (
            "45.6%",
            "useful MXU",
            "expert MLP, 96.5M MACs in 66 compiled steps; weights preloaded in VMEM, no DRAM traffic (busy 79%)",
        ),
        ("68.2%", "useful VPU", "SiLU x up 50x2048, data preloaded in VMEM (busy 70%)"),
    ]
):
    x = 0.5 + i * 2.5
    box(s, x, 1.3, 2.35, 1.05, [], fill=TINT, shape=MSO_SHAPE.RECTANGLE, name=f"Stat {i}")
    tx(
        s,
        x + 0.1,
        1.33,
        2.15,
        1.0,
        [
            {
                "runs": [
                    (big, {"bold": True, "size": 24, "color": NAVY}),
                    ("  " + lab, {"bold": True, "size": 10, "color": NAVY}),
                ],
                "space": 0,
            },
            {"runs": [(sub, {"size": 7.5, "color": GRAY})]},
        ],
    )
p11 = R.get("fs_p11_useful")
chart(
    s,
    XL_CHART_TYPE.COLUMN_CLUSTERED,
    0.5,
    2.45,
    4.85,
    2.75,
    ["Expert MLP matmuls\n(50 tokens)", "SigLIP q projection\n(1024 tokens)"],
    [
        ("In VMEM (MLP: FireSim tapeout; SigLIP: npu_model)", (45.6, 38.6)),
        ("From DRAM: npu_model", (5.4, 22.6)),
        ("From DRAM: FireSim tapeout", (None, p11 if p11 else 8.5)),
        ("DRAM bound at 0.53 B/cycle [Analytical]", (2.6, 8.8)),
    ],
    [NAVY, LBLUE, GOLD, MGRAY],
    title="Same layer: weights in VMEM vs streamed from DRAM (useful MXU %)",
    numfmt="0.0",
    maxv=60,
    gap=60,
    name="VMEM vs DRAM chart",
    size=8,
)
mlp = chart(
    s,
    XL_CHART_TYPE.BAR_STACKED,
    5.6,
    1.3,
    3.9,
    1.95,
    ["MLP tile"],
    [
        ("Useful", (45.6,)),
        ("Padding: 50 of 64 rows", (17.3,)),
        ("Fill/drain, weight push", (16.3,)),
        ("Idle: waits on VPU", (20.8,)),
    ],
    [NAVY, GOLD, LBLUE, LGRAY],
    title=f"{FS}\nwhere the 45.6% tile's MXU0 cycles go (%)",
    numfmt="0",
    maxv=100,
    label_pos=XL_LABEL_POSITION.CENTER,
    name="MLP split",
    size=8,
)
white_labels(mlp, 0, "0.0")
tx(
    s,
    5.6,
    3.35,
    3.9,
    1.85,
    [
        {
            "runs": [
                ("Max for this tile: 78% ", {"bold": True, "size": 9, "color": NAVY}),
                ("[Analytical]: only 50 action tokens fill the 64-row MXU.", {"size": 9}),
            ],
            "space": 4,
        },
        {
            "runs": [
                ("Why lower elsewhere: ", {"bold": True, "size": 9, "color": NAVY}),
                (
                    "attention waits for softmax on the VPU between QK and PV; kernels that read weights from DRAM are bound by 0.53 B/cycle "
                    "(vision q_proj runs at 98% of that floor).",
                    {"size": 9},
                ),
            ],
            "space": 4,
        },
        {
            "runs": [
                ("With DRAM: ", {"bold": True, "size": 9, "color": NAVY}),
                (
                    "loading this tile's 4.5 MB at 0.53 B/cycle takes ~8.5M cycles vs 0.2M of compute, so end to end it would be ~1-2%. Best measured incl. DRAM: vision q_proj.",
                    {"size": 9},
                ),
            ],
            "space": 4,
        },
        {
            "runs": [
                (
                    "All FireSim runs on the taped-out SoC, exact vs npu_model; silicon = compiler MACs / silicon cycles.",
                    {"size": 8, "color": GRAY},
                )
            ]
        },
    ],
)

# ============================================================ 8. whole flow step
s = setup("One Whole Flow Step on FireSim (Taped-Out SoC)")
fl = R.get("fs_flow_opt")  # (conversion, io, atlas, host regions) G cycles
cats = ["First exact build (18.2G)"]
vals = [(9.67,), (4.07,), (3.76,), (0.65,)]
if fl:
    cats.append(f"+ zero-copy reshapes + weights converted once ({sum(fl):.1f}G)")
    vals = [v + (fl[i],) for i, v in enumerate(vals)]
fc = chart(
    s,
    XL_CHART_TYPE.BAR_STACKED,
    0.5,
    1.3,
    5.4,
    2.4,
    cats,
    [
        ("Host f32/bf16 conversion", vals[0]),
        ("Host I/O copies", vals[1]),
        ("Atlas running", vals[2]),
        ("Host-side regions", vals[3]),
    ],
    [LGRAY, MGRAY, NAVY, GOLD],
    title=f"{FS} flow step time (G cycles), bit-exact",
    numfmt="0.0",
    reverse=True,
    gap=50,
    label_pos=XL_LABEL_POSITION.CENTER,
    name="Flow split",
    size=8,
)
white_labels(fc, 2, "0.0")
chart(
    s,
    XL_CHART_TYPE.BAR_CLUSTERED,
    6.1,
    1.3,
    3.4,
    2.4,
    ["First exact build", "+ weight reuse in matmuls", "+ drop redundant conversions"],
    [("M cycles", (1888, 756, 632))],
    [NAVY],
    title=f"{NPU}\nAtlas kernel cycles per step (M)",
    legend=False,
    numfmt="#,##0",
    reverse=True,
    name="NPU flow chart",
    size=8,
)
rows = [
    ["Where the time goes", "Why", "Fix (status)"],
    [
        "Host conversion + copies",
        "f32 <-> bf16 and packing on the CPU around every call",
        "zero-copy reshapes + one-time weight conversion (-71% host bytes, done); keep values in Atlas format next",
    ],
    [
        "Atlas kernels",
        "many small launches re-read activations from DRAM",
        "fusion and weight reuse (done); keep activations in VMEM next",
    ],
    ["Floor", "98 MB of weights at 0.53 B/cycle = 185M cycles", ""],
]
table(s, 0.5, 3.85, 9.0, rows, [2.0, 3.5, 3.5], size=8, rowh=0.28, name="Flow table", hl=(3,))
u = R.get("fs_flow_useful", "0.14% of Atlas time, 0.03% of the whole step")
tx(
    s,
    0.5,
    5.05,
    9.0,
    0.25,
    [[("Useful MXU (5.2 GMAC / measured cycles): ", {"bold": True, "size": 8.5, "color": NAVY}), (u, {"size": 8.5})]],
)

# ============================================================ 9. silicon
s = setup("Silicon: Cycle-Exact With npu_model")
ph = [
    "Back up VMEM/IMEM (JTAG)",
    "Upload program + weights",
    "Run phase on Atlas",
    "Read cycles + instructions",
    "Hash all 1 MiB VMEM",
    "Next phase: data stays in VMEM",
]
for i, t in enumerate(ph):
    y = 1.32 + i * 0.47
    box(
        s,
        0.5,
        y,
        2.6,
        0.38,
        [(t, {"size": 8.5, "bold": False, "color": WHITE if i == 2 else NAVY})],
        fill=NAVY if i == 2 else TINT,
        shape=MSO_SHAPE.RECTANGLE,
        align=PP_ALIGN.LEFT,
        name=f"Board step {i}",
    )
    if i < len(ph) - 1:
        arrow(s, 1.8, y + 0.39, 1.8, y + 0.46, color=GRAY, width=1)
rows = [
    ["Run (all exact)", "Steps", "Silicon cycles", "npu_model cycles"],
    ["Matmul tile, K=720", "1", "3,575", "3,575"],
    ["Attention head 0", "17", "151,417", "151,417"],
    ["Expert gate tile", "1", "20,116", "20,116"],
    ["Gate tile + earlier FP8 packing", "1", "18,948", "18,948"],
    ["Expert MLP tile", "65", "476,370", "476,370"],
]
table(s, 3.35, 1.35, 6.15, rows, [2.0, 0.8, 1.65, 1.7], size=9, rowh=0.32, name="Board table", hl=(4,))
chart(
    s,
    XL_CHART_TYPE.BAR_CLUSTERED,
    3.35,
    3.4,
    3.6,
    1.8,
    ["Matmul tile, K=720", "Expert gate tile", "+ earlier FP8 packing"],
    [("Useful MXU", (20.1, 22.4, 23.7))],
    [NAVY],
    title=f"{SI} useful MXU = MACs / cycles (%)",
    legend=False,
    numfmt="0.0",
    reverse=True,
    maxv=30,
    name="Board util chart",
    size=8,
)
tx(
    s,
    7.1,
    3.45,
    2.4,
    1.8,
    [
        [
            (
                "Exact = same output bytes, same 1 MiB VMEM hash and the same cycle count as npu_model after every phase. "
                "No busy counters or DRAM on the board, so silicon reports cycles; utilization comes from them.",
                {"size": 8.5, "color": GRAY},
            )
        ]
    ],
)

# ============================================================ 10. accuracy + next
s = setup("Accuracy and Next Steps")
chart(
    s,
    XL_CHART_TYPE.LINE_MARKERS,
    0.5,
    1.3,
    5.4,
    3.7,
    [str(i) for i in range(10)],
    [
        ("Atlas vs TorchAO FP8 model", (0.57, 1.38, 2.56, 3.98, 5.40, 6.55, 7.62, 8.22, 8.58, 9.76)),
        ("Atlas vs same FP8 math in F32", (0.56, 1.36, 2.49, 3.91, 5.34, 6.52, 7.55, 8.09, 8.19, 8.33)),
        ("Our FP8 graph in F32 vs TorchAO", (0.30, 0.53, 0.77, 1.00, 1.24, 1.54, 1.95, 2.43, 3.43, 6.13)),
    ],
    [NAVY, GOLD, MBLUE],
    title=f"{NPU} action-state error per flow step (rel. RMS %)",
    numfmt="0.0",
    labels=False,
    name="Accuracy chart",
    gap=None,
    size=8,
)
steps = [
    ("Full inference on FireSim", "every stage on the taped-out SoC, summed (running)"),
    ("Remove CPU-side format conversion", "keep values in Atlas format between kernels; ~half of a flow step today"),
    ("Activations in VMEM", "493 MB -> ~100 MB DMA per flow step"),
    ("Fewer bytes per matmul", "store outputs in FP8; fuse the next op into the matmul"),
    ("Accuracy", "BF16 rounding compounds over 10 steps; per-region error budget"),
]
for i, (h, d) in enumerate(steps):
    y = 1.35 + i * 0.74
    box(
        s,
        6.15,
        y,
        0.36,
        0.36,
        [(str(i + 1), {"size": 10, "bold": True, "color": NAVY})],
        fill=GOLD,
        shape=MSO_SHAPE.OVAL,
        name=f"Next {i}",
    )
    tx(
        s,
        6.6,
        y - 0.04,
        2.9,
        0.7,
        [
            {"runs": [(h, {"bold": True, "size": 9.5, "color": NAVY})], "space": 1},
            {"runs": [(d, {"size": 8.5, "color": GRAY})]},
        ],
    )

prs.save(dst)
print("saved", dst)
