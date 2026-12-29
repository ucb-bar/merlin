"""LoopConv.scala. Derive the controller's pixel blocks, weight tiles and issue counts."""

from . import BLOCKS, PLAIN, STRIDE, ceil_div, wrapped


def geometry():
    # Tensor dimensions and tile extents can occupy fields with the same name in different words.
    fields = [
        dict(batch_size="batch", in_rows="input_rows", in_channels="input_channels",
             out_channels="output_channels", out_rows="output_rows", pool_out_rows="pool_output_rows",
             out_cols="output_columns", stride="stride", padding="padding"),
        dict(pool_padding="pool_padding", pool_stride="pool_stride", pool_size="pool_size",
             pool_out_cols="pool_output_columns", kernel_dim="kernel_dim", pochs="channels",
             pocols="columns", porows="rows", batches="batches"),
        dict(lpad="left_padding", kchs="kernel_channels", kcols="kernel_columns", krows="kernel_rows",
             in_cols="input_columns", dpad="down_padding", upad="up_padding", rpad="right_padding"),
        dict(kernel_dilation="kernel_dilation", orows="output_rows", ocols="output_columns",
             out_stride="output_stride", weight_stride="weight_stride", in_stride="input_stride"),
        dict(weights="weight_address", output="output_address"),
        dict(bias="bias_address", input="input_address"),
    ]
    return {f"LOOP_CONV_WS_CONFIG_{i}": word for i, word in enumerate(fields, 1)}


def input_window():
    window = {}
    for axis, low, high in (("rows", "upad", "dpad"), ("cols", "lpad", "rpad")):
        window[f"i{axis}_unpadded"] = (
            f"(o{axis} * stride + k{axis} + (kernel_dilation - 1) * (k{axis} - 1) - 1 "
            f"- {low} - {high} + input_dilated) >> input_dilated")
        for pad in (low, high):
            window[f"{pad}_u"] = f"({pad} + input_dilated) >> input_dilated"
    window.update(
        in_step="1 << downsample", in_block="DIM << downsample",
        in_first_row="downsample * (upad_u % 2)",
        in_rows_read="(irows_unpadded - in_first_row + in_step - 1) >> downsample",
        in_pitch="transpose_input_3120 * batches + (1 - transpose_input_3120) * in_stride",
        in_outer="transpose_input_3120 * kchs + (1 - transpose_input_3120) * batches",
        in_inner="transpose_input_3120 * batches + (1 - transpose_input_3120) * kchs",
        in_row_stride="(transpose_input_3120 * batch_size + (1 - transpose_input_3120) * in_stride) << downsample",
        in_last_pixels="icols_unpadded % in_block",
        in_last_rows="(in_last_pixels >> downsample) + downsample * (in_last_pixels == 1) * DIM")
    return window


def work():
    """Dilated inputs skip alternating positions. Count first uses of weights separately."""
    channels = ceil_div("pochs", "DIM")
    taps = ceil_div("kchs", "DIM")
    batches = ceil_div("batches", "ex_batch_step")

    def live(axis, steps, first=False):
        even, odd = f"{axis}_even", f"{axis}_odd"
        if first:
            even, odd = f"({even} > 0)", f"({odd} > 0)"
        return f"(({steps} + 1) // 2 * {even} + {steps} // 2 * {odd})"

    return dict(
        in_inner_step="min(in_inner, block_len * DIM)",
        input_loads="in_outer * ((in_inner + in_inner_step - 1) // in_inner_step) "
                    "* ((irows_unpadded + dpad_u + upad_u + in_step - 1) >> downsample) "
                    "* ((lpad_u + DIM - 1) // DIM + (icols_unpadded + in_block - 1) // in_block + (rpad_u + DIM - 1) // DIM)",
        pixels_per_row="max(max_pixels_per_row, 1)", bias_och_step="min(pochs, block_len_acc * DIM)",
        weight_och_step="transpose_weight_0132 * DIM + (1 - transpose_weight_0132) * min(pochs, block_len * DIM)",
        weight_kch_step="transpose_weight_0132 * min(kchs, block_len * DIM) + (1 - transpose_weight_0132) * DIM",
        weight_loads=f"{ceil_div('pochs', 'weight_och_step')} * krows * kcols * {ceil_div('kchs', 'weight_kch_step')}",
        ex_batch_step="transpose_input_3120 * (DIM - 1) + 1",
        ex_col_step="transpose_input_3120 + (1 - transpose_input_3120) * (DIM << input_dilated)",
        kcol_steps="(kcols + pixels_per_row - 1) // pixels_per_row",
        orow_live_step="1 + input_dilated",
        orows_even="(orows - input_dilated * (upad % 2) + input_dilated) // orow_live_step",
        orows_odd="(orows - input_dilated * ((upad + kernel_dilation) % 2) + input_dilated) // orow_live_step",
        ocol_live_step="ex_col_step + transpose_input_3120 * input_dilated",
        ocols_even="(ocols - input_dilated * (lpad % 2) + ocol_live_step - 1) // ocol_live_step",
        ocols_odd="(ocols - input_dilated * ((lpad + pixels_per_row * kernel_dilation) % 2) "
                  "+ ocol_live_step - 1) // ocol_live_step",
        new_weights=f"{channels} * {live('orows', 'krows', True)} * {live('ocols', 'kcol_steps', True)} * {taps}",
        matmuls=f"{channels} * {taps} * {batches} * {live('orows', 'krows')} * {live('ocols', 'kcol_steps')}")


def launch():
    words = geometry()
    values = {name: f"{word}.{field}" for word, aliases in words.items() for name, field in aliases.items()}
    channels, pixels = ceil_div("pochs", "DIM"), ceil_div("ocols", "DIM")
    counts = dict(
        LOAD_CMD="(input != 0) * input_loads", LOAD2_CMD="(weights != 0) * weight_loads",
        LOAD3_CMD=f"(bias != 0) * batches * orows * {pixels} * {ceil_div('pochs', 'bias_och_step')}",
        PRELOAD_CMD="matmuls", COMPUTE_AND_FLIP_CMD="new_weights", COMPUTE_AND_STAY_CMD="matmuls - new_weights",
        STORE_CMD=f"(output != 0) * (no_pool * batches * orows * {pixels} * {channels} + (1 - no_pool) * batches * {channels})",
        CONFIG_CMD="(bias != 0) + (input != 0) + (weights != 0) + transpose_input_3120 + 2 * (output != 0 and not no_pool)")
    return dict(
        source="LoopConv.scala (gemmini 8c3f9923)", configured_by=list(words), slots=2,
        values={"DIM": "sw.mesh_dim", **values, **input_window(), **BLOCKS, **work()},
        shape=("batch_size in_rows in_cols in_channels out_rows out_cols out_channels kernel_dim stride padding "
               "batches orows ocols pochs krows kcols kchs pool_size pool_stride pool_padding pool_out_rows pool_out_cols").split(),
        addresses=["input", "weights", "bias", "output"], strides=["in_stride", "weight_stride", "out_stride"],
        unrolls_when="batches > 0 and orows > 0 and ocols > 0 and pochs > 0 and krows > 0 and kcols > 0 and kchs > 0 "
                     "and (input == 0 or irows_unpadded > 0 and icols_unpadded > 0 and "
                     "irows_unpadded < 1 << 16 and icols_unpadded < 1 << 16)",
        unrolls_to=counts, overwrites={"CONFIG_CMD.load": "bias != 0 or input != 0 or weights != 0",
                                      "CONFIG_CMD.execute": "transpose_input_3120",
                                      "CONFIG_CMD.store": "output != 0 and not no_pool"})


def weights(layout, when, step, rows, stride, columns):
    pitch = f"{step} * bytes.operand" if step else "bytes.operand"
    return dict(name="weights" + layout, address="weights", when=f"weights != 0 and {when}",
                repeat=[["krows", f"kernel_dim * {pitch}"], ["kcols", pitch]],
                rows=rows, row_stride=f"{stride} * bytes.operand" if stride else "bytes.operand",
                row_bytes=f"{columns} * bytes.operand")


def reads():
    repeats = [["in_outer", "in_rows * in_cols * in_pitch * bytes.operand"],
               ["in_rows_read", "in_step * in_cols * in_pitch * bytes.operand"]]
    inputs = dict(when="input != 0", row_stride="in_row_stride * bytes.operand", row_bytes="in_inner * bytes.operand")
    valid = ("krows > 0 and kcols > 0 and kchs > 0 and kernel_dilation > 0 and irows_unpadded > 0 and "
             "icols_unpadded > 0 and irows_unpadded < 1 << 16 and icols_unpadded < 1 << 16 and "
             "(((in_outer - 1) * in_rows * in_cols + (in_first_row + (in_rows_read - 1) * in_step) * in_cols + "
             "(icols_unpadded - 1) // in_block * in_block) * in_pitch + (in_inner - 1) // in_inner_step * in_inner_step) "
             "* bytes.operand < 1 << 32")
    return dict(requires="batches > 0 and pochs > 0 and input < 1 << config.DMA_ADDRESS_BITS and "
                         "weights < 1 << config.DMA_ADDRESS_BITS and bias < 1 << config.DMA_ADDRESS_BITS",
                regions=[
                    dict(inputs, name="input", rows="DIM", address="input + in_first_row * in_cols * in_pitch * bytes.operand",
                         repeat=repeats + [["icols_unpadded // in_block", "in_block * in_pitch * bytes.operand"]], requires=valid),
                    dict(inputs, name="input last pixel block", rows="in_last_rows", repeat=repeats,
                         address="input + (in_first_row * in_cols + icols_unpadded // in_block * in_block) * in_pitch * bytes.operand"),
                    weights("", "not depthwise and not transpose_weight_1203 and not transpose_weight_0132",
                            "in_channels * weight_stride", "kchs", "weight_stride", "pochs"),
                    weights(" depthwise", "depthwise", None, "min(DIM, kchs)", None, "min(pochs, block_len * DIM)"),
                    weights(" transposed 1203", "not depthwise and transpose_weight_1203", "out_channels",
                            "kchs", "kernel_dim * kernel_dim * out_channels", "pochs"),
                    weights(" transposed 0132", "not depthwise and not transpose_weight_1203 and transpose_weight_0132",
                            "out_channels * in_channels", "pochs", "in_channels", "kchs"),
                    dict(name="bias", when="bias != 0 and not no_bias", address="bias", row_bytes="pochs * bytes.accumulator"),
                ])


def output_blocks(transpose):
    name = "output transposed 1203" if transpose else "output"
    condition = "transpose_output_1203" if transpose else "not transpose_output_1203"
    common = dict(when=f"no_pool and {condition}", row_stride=STRIDE, row_bytes="pochs * element_bytes")
    last = "(ocols - 1) // DIM * DIM"
    if transpose:
        batch, pixel = "out_channels", "batch_size * out_channels"
        offset = f"(((orows - 1) * out_cols + {last}) * batch_size + batches - 1) * out_channels"
    else:
        batch, pixel = "out_rows * out_cols * out_stride", "out_stride"
        offset = f"((batches - 1) * out_rows * out_cols + (orows - 1) * out_cols + {last}) * out_stride"
    valid = f"orows > 0 and ocols > 0 and {PLAIN} and ({offset} + (pochs - 1) // DIM * DIM) * element_bytes < 1 << 32"
    repeat = [["batches", f"{batch} * element_bytes"], ["orows", f"out_cols * {pixel} * element_bytes"]]
    block = f"DIM * {pixel} * element_bytes"
    yield dict(common, name=name, rows="DIM", address="output", requires=valid, repeat=repeat + [["ocols // DIM", block]])
    yield dict(common, name=f"{name} last pixel block", rows="ocols % DIM", repeat=repeat,
               address=f"output + ocols // DIM * {block}")


def writes():
    def pool(name, when, rows, columns, **extra):
        return dict(name=name, when=f"not no_pool and {when}", address="output",
                    repeat=[["batches", "pool_out_cols * pool_out_rows * out_stride * element_bytes"],
                            [rows, "bits(pool_out_cols, 0, 8) * out_stride * element_bytes"]],
                    rows=columns, row_stride="out_stride * element_bytes", row_bytes="pochs * element_bytes", **extra)

    pixels = "bits(orows, 0, 8) * bits(ocols, 0, 8)"
    return dict(requires="batches > 0 and pochs > 0 and output < 1 << config.DMA_ADDRESS_BITS and "
                         "(no_pool or bits(pool_stride, 0, 2) != 0 or bits(pool_size, 0, 2) != 0)",
                when="output != 0", element_bytes=[dict(format="operand")], regions=[
                    *output_blocks(False), *output_blocks(True),
                    pool("pooled output", "bits(pool_stride, 0, 2) != 0",
                         wrapped("bits(porows, 0, 8)", 8), wrapped("bits(pocols, 0, 8)", 8)),
                    pool("one-dimensional output", "bits(pool_stride, 0, 2) == 0 and bits(pool_size, 0, 2) != 0",
                         "bits(orows, 0, 8)", "bits(ocols, 0, 8)", requires=f"{pixels} > 0 and {pixels} <= 1 << 12"),
                ])
