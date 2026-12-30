`include "VX_define.vh"
package VX_gpu_pkg;
`include "pkg.svh"
endpackage
module tb import VX_gpu_pkg::*; (
 input wire clk, pending_alm_empty, sched_empty, store_empty,
 input wire [1:0] mmu_empty,
 output wire issue_blocked,
 input wire [31:0] instr, base, rs1_data, rs2_data,
 input wire [1:0] req_wid,
 input wire [3:0] current_mask,
 input wire [4:0] current_count,
 input wire [5:0] current_events,
 input wire current_arrived,current_phase,
 input wire is_sync, is_arrive, event_done,

 input wire [31:0] input_word,store_word,
 output wire [31:0] load_word,store_bus,
 output wire [3:0] store_mask,
 output wire [31:0] addr,lin,
 output wire is_io,is_local,legal,
 output wire [4:0] next_c,bar_index,
 output wire [5:0] next_e,
 output wire next_p,next_a,
 output wire [3:0] next_m,release_bits);
`include "decode.svh"
`define USED_IREG(regname)
`define DECODE_TRAP_UOP ex_type = 1'b0
localparam EX_LSU=1, INST_OP_BITS=4;
logic ex_type;
logic [INST_OP_BITS-1:0] op_type;
typedef struct packed {logic is_store,is_float;logic [1:0] pack; logic [11:0] offset;} lsu_t;
struct packed {lsu_t lsu;} op_args;
always_comb begin
 ex_type = 0; op_type='0; op_args='0;
 case (opcode)
`include "forms.svh"
 default: ex_type=0;
 endcase
end
assign legal=ex_type&&!lsa_illegal;
localparam NUM_LANES=1;
typedef struct packed {logic is_addr_local;} attr_t;
attr_t [NUM_LANES-1:0] mem_req_attr_struct;
wire [NUM_LANES-1:0][31:0] lin_addr;
VX_lsu_agu a(.base(base),.stride(32'd0),.offset(op_args.lsu.offset),.pack(op_args.lsu.pack),.lin_addr(lin));
assign lin_addr[0]=lin;
VX_lsu_agu_swz swz(.lin_addr(lin),.addr(addr));
wire lane_is_om=0;
`include "lsu.svh"
 assign is_io=lane_is_io;
 assign is_local=mem_req_attr_struct[0].is_addr_local;
end
typedef struct packed {logic is_sync_bar,is_bar_arrive;} wctl_t;
typedef struct packed {wctl_t wctl;} wa_t;
typedef struct packed {wa_t op_args;logic [3:0] op_type;logic [0:0][31:0] rs2_data;} data_t;
struct packed {logic valid; data_t data;} execute_if;
assign execute_if.valid=1;
wire forder_release=0;
wire [0:0] warp_lsu_blocks=1;
struct packed {logic [0:0] lsu_sched_empty,lsu_sched_sent,lsu_store_empty;logic [1:0] mmu_empty;} warp_ctl_if;
assign warp_ctl_if.lsu_sched_sent=1;
assign warp_ctl_if.lsu_sched_empty=sched_empty;
assign warp_ctl_if.lsu_store_empty=store_empty;
assign warp_ctl_if.mmu_empty=mmu_empty;
assign execute_if.data.op_args.wctl.is_sync_bar=is_sync;
assign execute_if.data.op_args.wctl.is_bar_arrive=is_arrive;
wire is_bar=1'b1;
barrier_t bar;
`include "control.svh"
assign bar_index=wctl_bar_addr;
barrier_t req_data;
always_comb begin
 req_data=bar;
 if(event_done) begin req_data='0;req_data.is_event=1;end
end
`include "drain.svh"
assign issue_blocked=bar_drain;
wire req_valid=!bar_drain;
`include "bar.svh"
end
assign mask_r=current_mask;
assign count_r=current_count;
assign events_r=current_events;
assign phase_r=current_phase;
assign arrived_r=current_arrived;
assign next_m=mask_n;
assign next_c=count_n;
assign next_e=events_n;
assign next_p=phase_n;
assign next_a=arrived_n;
assign release_bits=unlock_valid_n ? unlock_mask_n : 0;
assign execute_if.data.op_type=op_type;
assign execute_if.data.rs2_data[0]=store_word;
localparam LSU_WORD_SIZE=4;
localparam REQ_ASHIFT=2;
wire [0:0][1:0] req_align, rsp_align;
assign req_align[0]=addr[1:0];
assign rsp_align=req_align;
wire [0:0][3:0] mem_req_byteen;
wire [0:0][31:0] mem_rsp_data;
assign mem_rsp_data[0]=input_word;
wire [3:0] rsp_op_type=op_type;
logic [0:0][31:0] mem_req_data,rsp_data;
`include "payload.svh"
assign load_word=rsp_data[0];
assign store_bus=mem_req_data[0];
assign store_mask=mem_req_byteen[0];
localparam INSTANCE_ID="bar";
wire reset=0;
wire [BAR_ADDR_W-1:0] store_waddr=bar_index;
`include "assertions.svh"
endmodule
