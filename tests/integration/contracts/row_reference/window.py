"""Wire the generated reader, multiplier and repeater with identity address translation."""

from pathlib import Path

HEADER = """module Chain(input clock,reset,valid,sink,dvalid,
     input [3:0] dsrc,dsize, input [127:0] ddata,
     input [39:0] vaddr, input [13:0] spaddr,input [15:0] ncols,repeats,stride,input [7:0] copies,cmd,
     output ready,dready,avalid,outvalid,last, output [3:0] asrc,asize,
     output [13:0] addr, output [31:0] aaddr,output [7:0] tag,bytes_read,
     output [15:0] mask,output [127:0] data);
"""


def reader(rtl: Path) -> str:
    decl = []
    inst = []

    def module(name, prefix, signals):
        text = (
            (rtl / (name + ".sv"))
            .read_text()
            .split("module " + name + "(")[1]
            .split(");")[0]
        )
        pins = []
        for line in text.splitlines():
            line = line.split("//")[0].replace(",", "").strip()
            if not line:
                continue
            typ, *rng, k = line.split()
            if typ == "output":
                value = prefix + "_" + k
                decl.append(f"wire {' '.join(rng)} {value};")
            elif k in ("clock", "reset"):
                value = k
            elif k in signals:
                value = signals[k]
            elif k.startswith(("io_req_bits_status_", "io_counter_")):
                value = "'0"
            else:
                raise KeyError((name, k))
            pins.append(f".{k}({value})")
        inst.append(f"{name} {prefix} (\n" + ",\n".join(pins) + "\n);")

    module(
        "StreamReader",
        "dma",
        {
            "auto_core_out_a_ready": "1'b1",
            "auto_core_out_d_valid": "dvalid",
            "auto_core_out_d_bits_opcode": "3'd1",
            "auto_core_out_d_bits_size": "dsize",
            "auto_core_out_d_bits_source": "dsrc",
            "auto_core_out_d_bits_data": "ddata",
            "io_req_valid": "valid",
            "io_req_bits_vaddr": "vaddr",
            "io_req_bits_spaddr": "spaddr",
            "io_req_bits_is_acc": "'0",
            "io_req_bits_accumulate": "'0",
            "io_req_bits_has_acc_bitwidth": "'0",
            "io_req_bits_scale": "32'h3f800000",
            "io_req_bits_len": "ncols",
            "io_req_bits_repeats": "repeats",
            "io_req_bits_pixel_repeats": "copies",
            "io_req_bits_block_stride": "stride",
            "io_req_bits_cmd_id": "cmd",
            "io_resp_ready": "mul_io_req_ready",
            "io_tlb_resp_miss": "'0",
            "io_tlb_resp_paddr": "paddr",
        },
    )
    scale = {
        "io_req_valid": "dma_io_resp_valid",
        "io_resp_ready": "rep_io_req_ready",
        "io_req_bits_scale_bits": "dma_io_resp_bits_scale",
        "io_req_bits_repeats": "dma_io_resp_bits_repeats",
        "io_req_bits_last": "dma_io_resp_bits_last",
    }
    for tag in (
        "addr",
        "is_acc",
        "accumulate",
        "pixel_repeats",
        "len",
        "bytes_read",
        "cmd_id",
    ):
        scale["io_req_bits_tag_" + tag] = "dma_io_resp_bits_" + tag
    for i in range(16):
        scale[f"io_req_bits_in_{i}"] = f"dma_io_resp_bits_data[{8 * i + 7}:{8 * i}]"
        scale[f"io_req_bits_tag_mask_{i}"] = f"dma_io_resp_bits_mask_{i}"
    module("VectorScalarMultiplier", "mul", scale)
    rep = {
        "io_req_valid": "mul_io_resp_valid",
        "io_resp_ready": "sink",
        "io_req_bits_laddr_is_acc_addr": "mul_io_resp_bits_tag_is_acc",
        "io_req_bits_laddr_data": "mul_io_resp_bits_tag_addr+mul_io_resp_bits_row[13:0]",
        "io_req_bits_len": "mul_io_resp_bits_tag_len[4:0]",
        "io_req_bits_pixel_repeats": "mul_io_resp_bits_tag_pixel_repeats[7:0]",
        "io_req_bits_last": "mul_io_resp_bits_last",
    }
    for tag in ("is_acc", "accumulate", "bytes_read", "cmd_id"):
        rep["io_req_bits_tag_" + tag] = "mul_io_resp_bits_tag_" + tag
    for i in range(16):
        rep[f"io_req_bits_in_{i}"] = f"mul_io_resp_bits_out_{i}"
        rep[f"io_req_bits_mask_{i}"] = f"mul_io_resp_bits_tag_mask_{i}"
    module("PixelRepeater_1", "rep", rep)
    top = (
        HEADER
        + """
     reg [31:0] paddr;
    """
        + "\n".join(decl + inst)
        + """
     always @(posedge clock) paddr <= dma_io_tlb_req_bits_tlb_req_vaddr[31:0];
     assign ready=dma_io_req_ready;
     assign dready=dma_auto_core_out_d_ready;
     assign avalid=dma_auto_core_out_a_valid;
     assign asrc=dma_auto_core_out_a_bits_source;
     assign asize=dma_auto_core_out_a_bits_size;
     assign aaddr=dma_auto_core_out_a_bits_address;
     assign outvalid=rep_io_resp_valid;
     assign last=rep_io_resp_bits_last;
     assign tag=rep_io_resp_bits_tag_cmd_id;
     assign bytes_read=rep_io_resp_bits_tag_bytes_read;
     assign addr=rep_io_resp_bits_laddr_data;
    """
    )
    for i in range(16):
        top += f" assign mask[{i}]=rep_io_resp_bits_mask_{i}; assign data[{8 * i + 7}:{8 * i}]=rep_io_resp_bits_out_{i};\n"
    return top + "endmodule\n"


def zero_fill() -> str:
    top = (
        HEADER
        + """
     // all_zeros on this path bypasses StreamReader. Scratchpad.scala:602-604 drives zero data.
     assign dready=0; assign avalid=0; assign asrc=0; assign asize=0; assign aaddr=0; assign data=0;
     wire wr_ready,wr_valid,wr_last,wr_acc,wr_add,rep_acc,rep_add;
     wire [15:0] wr_cols,wr_mask,rep_cols;
     wire [7:0] wr_copies,wr_cmd;
     wire [13:0] wr_addr;
     assign bytes_read=rep_cols[7:0];
     ZeroWriter wr(
       .clock(clock), .reset(reset),
       .io_req_ready(ready), .io_req_valid(valid),
       .io_req_bits_laddr_is_acc_addr(1'b0), .io_req_bits_laddr_accumulate(1'b0),
       .io_req_bits_laddr_data(spaddr), .io_req_bits_tag_cols(ncols),
       .io_req_bits_tag_pixel_repeats(copies), .io_req_bits_tag_cmd_id(cmd),
       .io_req_bits_cols(ncols[6:0]), .io_req_bits_block_stride(stride),
       .io_resp_ready(wr_ready), .io_resp_valid(wr_valid),
       .io_resp_bits_tag_cols(wr_cols), .io_resp_bits_tag_pixel_repeats(wr_copies),
       .io_resp_bits_tag_cmd_id(wr_cmd), .io_resp_bits_laddr_is_acc_addr(wr_acc),
       .io_resp_bits_laddr_accumulate(wr_add), .io_resp_bits_laddr_data(wr_addr),
       .io_resp_bits_last(wr_last)@out@
     );
     PixelRepeater rep(
       .clock(clock), .reset(reset),
       .io_req_ready(wr_ready), .io_req_valid(wr_valid),
       .io_req_bits_laddr_data(wr_addr), .io_req_bits_laddr_is_acc_addr(wr_acc),
       .io_req_bits_laddr_accumulate(wr_add), .io_req_bits_len(wr_cols[4:0]),
       .io_req_bits_pixel_repeats(wr_copies), .io_req_bits_last(wr_last),
       .io_req_bits_tag_cols(wr_cols), .io_req_bits_tag_cmd_id(wr_cmd),
       .io_resp_ready(sink), .io_resp_valid(outvalid),
       .io_resp_bits_laddr_is_acc_addr(rep_acc), .io_resp_bits_laddr_accumulate(rep_add),
       .io_resp_bits_laddr_data(addr), .io_resp_bits_last(last),
       .io_resp_bits_tag_cols(rep_cols), .io_resp_bits_tag_cmd_id(tag)@in@@final@
     );
    endmodule
    """
    )

    def lanes(signal, wire):
        return "".join(f",\n   .{signal}_{i}({wire}[{i}])" for i in range(16))

    return (
        top.replace("@out@", lanes("io_resp_bits_mask", "wr_mask"))
        .replace("@in@", lanes("io_req_bits_mask", "wr_mask"))
        .replace("@final@", lanes("io_resp_bits_mask", "mask"))
    )
