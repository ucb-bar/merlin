# ============================================================ 10. opt: graph passes
s = setup("Transformation 4: Graph Passes Remove Work")


def chip(x, y, w, t, fill=NAVY, col=WHITE, h=0.3):
    return box(
        s,
        x,
        y,
        w,
        h,
        [(t, {"size": 8, "bold": False, "color": col})],
        fill=fill,
        shape=MSO_SHAPE.RECTANGLE,
        name=f"chip {t} {x:.2f} {y:.2f}",
    )


def mini(x, y, before, after):
    # before row and after row of chips joined by arrows
    for row, (chips, yy) in enumerate(((before, y), (after, y + 0.4))):
        tx(
            s,
            x,
            yy,
            0.55,
            0.3,
            [[("before" if row == 0 else "after", {"size": 7.5, "italic": True, "color": GRAY})]],
            anchor=MSO_ANCHOR.MIDDLE,
        )
        cx = x + 0.6
        for k, (t, w, fill, col) in enumerate(chips):
            chip(cx, yy, w, t, fill, col)
            if k < len(chips) - 1:
                arrow(s, cx + w + 0.01, yy + 0.15, cx + w + 0.11, yy + 0.15, color=GRAY, width=1)
            cx += w + 0.12


cards = [
    (
        "Drop redundant conversions",
        "If a value is provably bf16-exact already (e.g. a bf16 product widened to f32), converting it back is an identity: drop the conversion.",
        "conversion regions per flow step 148 -> 50 (compiled plan)",
        [
            ("bf16 mul", 0.75, NAVY, WHITE),
            ("as f32", 0.6, LGRAY, NAVY),
            ("f32->bf16", 0.75, WARM, NAVY),
            ("quantize", 0.7, NAVY, WHITE),
        ],
        [("bf16 mul", 0.75, NAVY, WHITE), ("quantize", 0.7, NAVY, WHITE)],
    ),
    (
        "Zero-copy reshapes",
        "A reshape or copy whose output is a contiguous byte range of its input becomes a pointer offset instead of a launch.",
        "measured on npu_model: -546 launches, -62.8% host traffic, bit-identical",
        [("buffer", 0.6, NAVY, WHITE), ("copy launch", 0.85, WARM, NAVY), ("new buffer", 0.8, LGRAY, NAVY)],
        [("buffer", 0.6, NAVY, WHITE), ("view = base + offset", 1.45, LGRAY, NAVY)],
    ),
    (
        "Share identical FP8 casts",
        "Two quantizers with the same input, scale and attributes produce identical bytes: compute once and share the result.",
        "quantizer regions per flow step 180 -> 148 (compiled plan)",
        [
            ("x", 0.35, NAVY, WHITE),
            ("quant (q)", 0.75, WARM, NAVY),
            ("quant (k)", 0.75, WARM, NAVY),
            ("quant (v)", 0.75, WARM, NAVY),
        ],
        [("x", 0.35, NAVY, WHITE), ("quant once -> q, k, v", 1.5, LGRAY, NAVY)],
    ),
    (
        "Move fixed work out of the 10-step loop",
        "Work that depends only on the prompt runs once, not every step; only the 50 new rows are converted each step.",
        "step regions 1,252 -> 1,044, + preamble once (compiled plan)",
        [("10x: prefix K/V convert + project", 2.2, WARM, NAVY), ("attention", 0.75, NAVY, WHITE)],
        [("1x preamble", 0.9, LGRAY, NAVY), ("10x: 50 rows only", 1.2, WARM, NAVY), ("attention", 0.75, NAVY, WHITE)],
    ),
]
for i, (h, d, r, before, after) in enumerate(cards):
    x = 0.5 + (i % 2) * 4.6
    y = 1.3 + (i // 2) * 1.85
    box(s, x, y, 4.4, 1.75, [], fill=TINT, shape=MSO_SHAPE.RECTANGLE, name=f"Graph card {h}")
    tx(
        s,
        x + 0.12,
        y + 0.06,
        4.16,
        0.75,
        [
            {"runs": [(h, {"bold": True, "size": 10.5, "color": NAVY})], "space": 2},
            {"runs": [(d, {"size": 8.5})]},
        ],
    )
    mini(x + 0.12, y + 0.78, before, after)
    tx(
        s,
        x + 0.12,
        y + 1.5,
        4.16,
        0.25,
        [[("Effect: ", {"bold": True, "size": 8.5, "color": NAVY}), (r, {"size": 8.5, "color": GRAY})]],
    )
note(
    s,
    5.02,
    "Every rewrite is proven ",
    "(exact affine maps or bf16-exactness of the producer) and replayed from its receipt; otherwise refused.",
    h=0.3,
    size=9,
)
