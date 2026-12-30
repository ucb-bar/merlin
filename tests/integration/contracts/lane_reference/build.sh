#!/bin/bash
# The Python driver verifies each file hash before these ranges are read.
# Use the original immediate, opcode, lane input and result selections.
# Omit front-end, cross-warp and division logic.
set -euo pipefail
p="$1/hw/rtl"
{
  echo '`include "VX_platform.vh"'
  echo '`define VX_CFG_XLEN 32'
  echo '`define VX_CFG_EXT_M_ENABLE'
} >VX_define.vh
{
  echo '`include "VX_define.vh"'
  echo 'package VX_gpu_pkg;'
  head -n12 "$p/VX_gpu_pkg.sv"
  sed -n '214,220p;511p;545,546p;571p;586p;599,633p;661,665p;753,777p;1809,1817p' "$p/VX_gpu_pkg.sv"
  echo 'endpackage'
} >pkg.sv
{
  head -n12 "$p/core/VX_decode.sv"
  echo '`define USED_IREG(x)'
  sed -n '60p;62p;64,65p;126p;232p;238,250p;284,298p' "$p/core/VX_decode.sv"
  echo 'always_comb begin op_type=0; illegal=0; ex_type=0; op_args=0;'
  sed -n '467,511p' "$p/core/VX_decode.sv"
  echo 'default: illegal=1; endcase'
  sed -n '1448,1452p' "$p/core/VX_decode.sv"
} >decode.svh
sed -n '1,12p;37,131p;174,214p;241,292p' "$p/core/VX_alu_int.sv" >int.svh
sed -n '1,12p;35,57p;126,182p' "$p/core/VX_alu_muldiv.sv" >mul.svh
verilator -I. -I"$p" --output-split 0 --assert -DSIMULATION --top-module tb --timing --cc --main --exe -Wno-fatal \
  pkg.sv "$p"/libs/{VX_pipe_register,VX_multiplier,VX_shift_register}.sv "$p"/core/VX_alu_int_lane.sv tb.sv
make -j2 VM_PARALLEL_BUILDS=0 PYTHON3=python3 PYTHON=python3 -C obj_dir -f Vtb.mk \
  CXX=g++ LINK=g++ AR=ar CXXFLAGS='-std=c++20 -fcoroutines -O0' OPT_FAST=-O0 OPT_SLOW=-O0
