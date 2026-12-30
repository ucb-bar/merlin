"""LoopMatmul.scala. One tile template covers A, B, bias, result and residuals."""

from . import BLOCKS, PLAIN, STRIDE, ceil_div


def launch():
    bounds = "LOOP_WS_CONFIG_BOUNDS"
    values = dict(DIM="sw.mesh_dim")
    for axis in "IJK":
        values[axis] = f"{bounds}.max_{axis.lower()}"
        values[f"pad_{axis}"] = f"{bounds}.pad_{axis.lower()} % DIM"
    for pair in ("AB", "DC"):
        for operand in pair:
            values[operand] = f"LOOP_WS_CONFIG_ADDRS_{pair}.{operand.lower()}_address"
            values[f"{operand}_stride"] = f"LOOP_WS_CONFIG_STRIDES_{pair}.{operand.lower()}_stride"
    values.update(BLOCKS, layernorm="activation == 2 or activation == 4",
                  A_K="residual_add * J + (1 - residual_add) * K",
                  B_K="residual_add * I + (1 - residual_add) * K",
                  A_blocks="min(transpose_a * I + (1 - transpose_a) * A_K, block_len)",
                  B_blocks="min(transpose_b * B_K + (1 - transpose_b) * J, block_len)",
                  D_blocks="min(J, low_d * block_len + (1 - low_d) * block_len_acc)",
                  C_blocks="full_c + (1 - full_c) * min(J, block_len)")
    for x in "ABD":
        values[f"loads_{x}"] = f"{x} != 0 and not skip_load_{x.lower()}"
    values.update(executes="not skip_execute and not residual_add",
                  stores_C="C != 0 and not skip_store and (not scratchpad_only or residual_add)",
                  stores_spad="not skip_store and scratchpad_only and not residual_add",
                  resadd_steady="residual_add == latest(LOOP_WS.residual_add, residual_add)")
    counts = dict(
        LOAD_CMD=f"loads_A * (transpose_a * {ceil_div('I', 'A_blocks')} * A_K + "
                 f"(1 - transpose_a) * I * {ceil_div('A_K', 'A_blocks')})",
        LOAD2_CMD=f"loads_B * (transpose_b * J * {ceil_div('B_K', 'B_blocks')} + "
                  f"(1 - transpose_b) * {ceil_div('J', 'B_blocks')} * B_K)",
        LOAD3_CMD=f"loads_D * I * {ceil_div('J', 'D_blocks')}",
        PRELOAD_CMD="executes * I * J * K", COMPUTE_AND_FLIP_CMD="executes * J * K",
        COMPUTE_AND_STAY_CMD="executes * (I - 1) * J * K",
        STORE_CMD=f"stores_C * {ceil_div('J', 'C_blocks')} * (layernorm * 3 * (I * DIM - pad_I) + (1 - layernorm) * I)",
        CONFIG_CMD="stores_C * layernorm * 3 * (I * DIM - pad_I)", STORE_SPAD_CMD="stores_spad * I * J")
    registers = "BOUNDS ADDRS_AB ADDRS_DC STRIDES_AB STRIDES_DC SPAD_AB"
    return dict(source="LoopMatmul.scala (gemmini 8c3f9923)", slots=2, values=values,
                configured_by=[f"LOOP_WS_CONFIG_{key}" for key in registers.split()],
                shape="I J K pad_I pad_J pad_K".split(), addresses=list("ABCD"),
                strides=[f"{x}_stride" for x in "ABCD"], unrolls_when="I > 0 and J > 0 and K > 0",
                unrolls_to=counts, overwrites={"CONFIG_CMD.normalization": "stores_C and layernorm"})


def tiles(x, axes, *, transpose=False, residual=False):
    """B always reads full tiles. Other operands shorten the final row tile."""
    rows, cols = axes
    name = x
    when = "not layernorm" if x == "C" else f"loads_{x}"
    if residual:
        name += " residual"
        when += " and residual_add"
    elif x in ("A", "B"):
        name += " transposed" if transpose else ""
        flag = f"transpose_{x.lower()}"
        when += f" and {flag if transpose else 'not ' + flag} and not residual_add"
    streams = {"A": 0, "B": 1, "D": 2}
    bank = f"CONFIG_CMD.load.state{streams[x]}" if x in streams else None
    width = "bytes.operand" if x in "AB" else "element_bytes"
    stride = f"{x}_stride * DIM * {width}"
    bound = (f"(({rows} - 1) * {x}_stride + ({cols} - 1) // {x}_blocks * {x}_blocks) "
             f"* DIM * {width} < 1 << 32")
    common = dict(when=when, row_stride=f"{bank}.host_stride_bytes" if bank else STRIDE,
                  row_bytes=f"({cols} * DIM - pad_{cols}) * {width}")
    if residual:
        bound = f"not transpose_{x.lower()} and {bank}.shrink and {bound}"
    if x == "D":
        common.update(element_bytes=[dict(when="low_d", format="operand"), dict(format="accumulator")],
                      requires=f"low_d == {bank}.shrink")
        bound = f"{common['requires']} and {bound}"
    count = rows if x == "B" else f"{rows} - 1"
    yield dict(common, name=name, address=x, rows="DIM", repeat=[[count, stride]], requires=bound)
    if x != "B":
        yield dict(common, name=f"{name} last row tile", rows=f"DIM - pad_{rows}",
                   address=f"{x} + ({count}) * {stride}")


def reads():
    return dict(requires="I > 0 and J > 0 and K > 0 and A < 1 << config.DMA_ADDRESS_BITS and "
                         "B < 1 << config.DMA_ADDRESS_BITS and D < 1 << config.DMA_ADDRESS_BITS",
                regions=[
                    *tiles("A", "IK"),
                    *tiles("A", "KI", transpose=True),
                    *tiles("A", "IJ", residual=True),
                    *tiles("B", "KJ"),
                    *tiles("B", "JK", transpose=True),
                    *tiles("B", "IJ", residual=True),
                    *tiles("D", "IJ"),
                ])


def writes():
    normalized = dict(when="layernorm", rows="I * DIM - pad_I", row_stride="C_stride * bytes.operand")
    return dict(when="stores_C or not resadd_steady",
                requires="resadd_steady and I > 0 and J > 0 and not scratchpad_only and "
                         f"C < 1 << config.DMA_ADDRESS_BITS and C_stride < 1 << config.DMA_ADDRESS_BITS and {PLAIN}",
                element_bytes=[dict(when="full_c", format="accumulator"), dict(format="operand")],
                regions=[
                    *tiles("C", "IJ"),
                    dict(normalized, name="C, layernorm or softmax", address="C",
                         requires="((I * DIM - pad_I - 1) * C_stride + (J - 1) // C_blocks * C_blocks * DIM) "
                                  "* bytes.operand < 1 << 32",
                         repeat=[["J - 1", "DIM * bytes.operand"]], row_bytes="DIM * element_bytes"),
                    dict(normalized, name="C last column tile, layernorm or softmax",
                         address="C + (J - 1) * DIM * bytes.operand", row_bytes="(DIM - pad_J) * element_bytes"),
                ])
