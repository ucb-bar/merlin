`include "VX_define.vh"
module tb import VX_gpu_pkg::*; ();
    localparam NUM_LANES=4;
    localparam PID_BITS=0;
    typedef struct packed { logic is_cond_neg; } wctl_t;
    typedef struct packed { wctl_t wctl; } op_args_t;
    typedef struct packed { logic [3:0] tmask; logic [31:0] PC; } header_t;
    typedef struct packed { header_t header; op_args_t op_args; logic [3:0][31:0] rs1_data,rs2_data; } data_t;
    typedef struct packed { data_t data; } port_t;
    port_t execute_if;
    logic clk,reset;
    logic [1:0] wid;
    logic is_split,is_join;
    wire wctl_valid=is_split || is_join;
    wire split_valid, sjoin_valid,join_valid,join_is_dvg,join_is_else;
    wire [3:0] join_tmask;
    wire [31:0] join_pc;
    wire [1:0] stack_ptr, join_wid;
    logic is_pred;
    struct packed { logic [3:0] tmask; } tmc;
    split_t split;
    join_t sjoin;
    `include "slice.svh"
    VX_split_join #(.OUT_REG(0)) dut(.stack_wid(wid), .*);
    task automatic tick;
      #1; clk=1; #1; clk=0; #1;
    endtask
    int n,divs,uni;
    logic [3:0] first, other;
    initial begin
      clk=0; reset=1; is_split=0; is_join=0; execute_if='0; wid=0; tick(); reset=0;
      for(int a=1;a<16;a++) begin
        execute_if.data.header.tmask=a[3:0];
        for(int k=0;k<4;k++) begin
          execute_if.data.rs1_data[k]=k;
          execute_if.data.rs2_data[k]=1<<k;
        end
        #1; $display("leader %0d %0d %0d",a,rs1_data,rs2_data);
      end
      for (int w=0;w<4;w++) for (int inv=0;inv<2;inv++)
      for (int a=1;a<16;a++) for (int p=0;p<16;p++) begin
        n++; wid=w[1:0]; execute_if.data.header.tmask=a[3:0]; execute_if.data.header.PC=32'h8000+n*8;
        execute_if.data.op_args.wctl.is_cond_neg=inv[0];
        for(int k=0;k<4;k++) execute_if.data.rs1_data[k]={31'h7fffffff,p[k]};
        is_split=1; is_join=0; is_pred=1; execute_if.data.rs2_data={4{32'(w*5)}}; #1;
        $display("pred %0d %0d %0d %0d %0d",inv,a,p,rs2_data,tmc.tmask);
        if(stack_ptr!=0) $fatal(1,"nonempty stack");
        first=split.is_dvg ? split.then_tmask : a[3:0];
        other=split.is_dvg ? split.else_tmask : 4'h0;
        $display("mask %0d %0d %0d %0d %0d %0d",w,inv,a,p,first,other);
        tick(); is_split=0; is_join=1; execute_if.data.rs1_data='0; execute_if.data.header.tmask=first; #1;
        if(!join_valid || join_wid!=wid) $fatal(1,"invalid join");
        if(other!=0) begin
          divs++;
          if(stack_ptr!=1 || !join_is_dvg || !join_is_else || join_tmask!=other || join_pc!=execute_if.data.header.PC+4) $fatal(1,"bad else");
          tick(); execute_if.data.header.tmask=other; #1;
          if(stack_ptr!=1 || !join_is_dvg || join_is_else || join_tmask!=a[3:0]) $fatal(1,"bad restore");
        end else begin
          uni++; if(stack_ptr!=0 || join_is_dvg) $fatal(1,"uniform branch stacked");
        end
        tick(); is_join=0; #1;
        if(stack_ptr!=0) $fatal(1,"stack leak");
      end
      $display("OK %0d cases %0d divergent %0d uniform",n,divs,uni);
      // Fill all stacks in lockstep, taking the larger deferred arm to nest again.
      for(int depth=0;depth<3;depth++) for(int w=0;w<4;w++) begin
          wid=w[1:0]; is_pred=0; is_join=0; is_split=1;
          execute_if.data.op_args.wctl.is_cond_neg=0;
          execute_if.data.header.tmask=4'hf<<depth;
          execute_if.data.header.PC=32'h9000+w*32+depth*4;
          for(int k=0;k<4;k++) execute_if.data.rs1_data[k]=(k==depth)?32'd1:32'd0;
          #1;
          if(stack_ptr!=depth[1:0] || !split.is_dvg || split.then_tmask!=(4'd1<<depth)) $fatal(1,"bad nested split");
          tick(); is_split=0; is_join=1; execute_if.data.rs1_data={4{depth}}; execute_if.data.header.tmask=4'd1<<depth; #1;
          if(stack_ptr!=2'(depth+1) || !join_is_dvg || !join_is_else || join_tmask!=(4'hf<<(depth+1)) ||
             join_pc!=execute_if.data.header.PC+4 || join_wid!=wid) $fatal(1,"bad nested join");
          $display("nest %0d %0d %0d %0d %0d",w,depth,stack_ptr,join_tmask,join_pc);
          tick(); is_join=0;
      end
      for(int depth=2;depth>=0;depth--) for(int w=3;w>=0;w--) begin
          wid=w[1:0]; is_join=1; execute_if.data.rs1_data={4{depth}}; execute_if.data.header.tmask=4'hf<<(depth+1); #1;
          if(stack_ptr!=2'(depth+1) || !join_is_dvg || join_is_else || join_tmask!=(4'hf<<depth) ||
             join_pc!=32'h9004+w*32+depth*4 || join_wid!=wid) $fatal(1,"bad reconvergence");
          $display("restore %0d %0d %0d %0d %0d",w,depth,stack_ptr,join_tmask,join_pc);
          tick(); is_join=0; #1;
          if(stack_ptr!=depth[1:0]) $fatal(1,"bad nested pop");
      end
      $display("OK nested four interleaved warps, each reached depth 3 then complete restoration");
      $finish;
    end
endmodule
