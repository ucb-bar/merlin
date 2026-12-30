`include "VX_define.vh"
module tb import VX_gpu_pkg::*; ();
  localparam NUM_LANES = 4;
  bit clk, reset, illegal;
  logic [31:0] instr, a, b, mask, ex_type;
  logic [INST_OP_BITS-1:0] op_type;
  typedef struct packed {alu_args_t alu;} args_t;
  typedef struct packed {logic [3:0] tmask; logic [31:0] PC;} header_t;
  typedef struct packed {
    header_t header;
    args_t op_args;
    logic [INST_OP_BITS-1:0] op_type;
    logic [3:0][31:0] rs1_data, rs2_data, rs3_data;
  } data_t;
  args_t op_args;
  struct packed {logic valid; data_t data;} execute_if;
  `include "decode.svh"

  always_comb begin
    execute_if='0;
    execute_if.valid=!illegal;
    execute_if.data.header.tmask=mask[3:0];
    execute_if.data.op_args=op_args;
    execute_if.data.op_type=op_type;
    for (int j=0;j<4;j++) begin
      execute_if.data.rs1_data[j]=a ^ (32'hfafe0001*j);
      execute_if.data.rs2_data[j]=b + (32'h40008011*j);
    end
  end

  `include "int.svh"
  // VOTE, WGATHER and SHFL are outside this arithmetic-only test.
  assign last_tid='0;
  assign vote_result='0;
  assign shfl_result='0;

  if (1) begin : md
    `include "mul.svh"
    assign mul_ready_out=1;
  end

  wire is_mul=op_args.alu.xtype==ALU_TYPE_MULDIV;
  wire [3:0][31:0] result=is_mul ? md.mul_result_out : alu_result;
  task automatic tick;
    #1; clk=1; #1; clk=0; #1;
  endtask
  int fp, n;
  initial begin
    reset=1; repeat(3) tick(); reset=0;
    fp=$fopen("in.txt","r"); assert(fp!=0);
    while ($fscanf(fp,"%x %x %x %x\n",instr,a,b,mask)==4) begin
      #1;
      if (illegal) begin
        $display("ILLEGAL %08x",instr);
        continue;
      end
      assert(ex_type==EX_ALU && (is_mul||op_args.alu.xtype==ALU_TYPE_ARITH));
      if (is_mul) begin
        repeat (`LATENCY_IMUL) tick();
        assert(md.mul_valid_out && md.mul_hdr_out.tmask==mask[3:0]);
      end
      $display("R %08x %08x %08x %08x %08x", instr,result[0],result[1],result[2],result[3]);
      n++;
    end
    $display("checked %d words",n);
    $finish;
  end
endmodule
